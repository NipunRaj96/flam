"""
Unified Multi-Platform Form Executor.

Drives Playwright using on-demand JSON configs loaded from /form_knowledge_base/.
Handles:
1. Standard single-page forms (Google Forms, MS Forms, Notion Forms).
2. Multi-page pagination loops (detects Next button vs Submit button, advances through sections).
3. Conversational step-by-step forms (Typeform: fills active block, clicks OK/Enter, advances).
4. All field types: short_text, paragraph, radio, checkbox, dropdown.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from playwright.async_api import Browser, Locator, Page, Playwright, async_playwright

from executor.confirm import phrases_on, wait_for_confirmation
from executor.knowledge_base import load_platform_config
import egress_proxy
from net_guard import _BROWSER_ARGS, _PAGE_OPTS, guard_page

if TYPE_CHECKING:
    from generator.answer_generator import AnswerGenerator
    from intake.post import PostInfo

logger = logging.getLogger(__name__)

RECEIPTS_DIR = Path(__file__).resolve().parent.parent / "receipts"
RECEIPTS_DIR.mkdir(exist_ok=True)

_CONTROLS = (
    "input:not([type='hidden']), textarea, select, [role='radio'], [role='checkbox'], "
    "[role='listbox'], [role='combobox'], [role='slider']"
)


def _entry(question: str, field_type: str, result, handle: Optional[dict] = None) -> dict:
    return {
        "question":          question,
        "value":             result.value,
        "field_type":        field_type,
        "skipped":           result.value is None,
        "flagged":           result.flagged,
        "source":            result.source,
        "context_keys_used": result.context_keys_used,
        "note":              result.note,
        "_handle":           handle,
    }


def _unsupported(question: str) -> dict:
    return {
        "question": question, "value": None, "field_type": "unsupported", "skipped": True,
        "flagged": True, "source": "manual_required", "context_keys_used": [],
        "note": "I can't fill this kind of question.", "_handle": None,
    }


class FormExecutor:
    """
    Long-lived Playwright executor capable of driving any platform defined in /form_knowledge_base/.
    """

    def __init__(self) -> None:
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None

    async def start(self) -> None:
        self._playwright = await async_playwright().start()
        self._browser = await self._playwright.chromium.launch(
            headless=True, args=_BROWSER_ARGS, **egress_proxy.launch_options(await egress_proxy.start()))
        logger.info("FormExecutor started (browser launched)")

    async def stop(self) -> None:
        if self._browser:
            await self._browser.close()
        if self._playwright:
            await self._playwright.stop()
        logger.info("FormExecutor stopped")

    # -----------------------------------------------------------------------
    # fill — universal dispatch by platform_id
    # -----------------------------------------------------------------------

    async def fill(
        self,
        platform_id: str,
        form_url: str,
        generator: AnswerGenerator,
        jd_text: str = "",
        context: Optional[dict[str, str]] = None,
        user_template: Optional[str] = None,
        post: Optional["PostInfo"] = None,
    ) -> tuple[Page, list[dict], list[str]]:
        """
        Navigate to form_url and fill it. Leaves the page open for submit() / cancel().
        Returns (page, filled_fields, notes). Notes are warnings to show in the preview.
        """
        assert self._browser is not None, "Call start() first."
        config = load_platform_config(platform_id)
        nav_type = config.get("navigation", {}).get("type", "standard")

        page = await self._browser.new_page(**_PAGE_OPTS)
        await guard_page(page)
        try:
            logger.info("Navigating to %s (%s)", form_url, platform_id)
            await page.goto(form_url, wait_until="domcontentloaded", timeout=35_000)
            try:
                await page.wait_for_load_state("networkidle", timeout=8_000)
            except Exception:
                pass  # chatty pages never go idle; the content is already there

            if "accounts.google.com" in page.url:
                raise RuntimeError("This form needs a Google sign-in, which I can't do. Open it yourself.")

            args = (page, config, generator, jd_text, context, user_template, post)
            if nav_type == "conversational":
                filled_fields = await self._fill_conversational(*args)
            else:
                filled_fields = await self._fill_standard_or_paginated(*args)

            if not filled_fields:
                raise RuntimeError("I couldn't find any questions on that page. The link may be wrong or the form closed.")
        except BaseException:  # incl. cancellation from the fill timeout: never leave a page running
            await page.close()
            raise

        notes: list[str] = []
        unsupported = [f["question"] for f in filled_fields if f["field_type"] == "unsupported"]
        if unsupported:
            notes.append(
                f"{len(unsupported)} question(s) are a type I can't fill (file upload, date, grid...). "
                "If they are required, this form may reject the submission."
            )
        filled_count = sum(1 for f in filled_fields if not f["skipped"])
        logger.info("Fill complete on %s: %d filled, %d need the user", platform_id, filled_count, len(filled_fields) - filled_count)
        return page, filled_fields, notes

    # -----------------------------------------------------------------------
    # 1. Standard & Paginated Form Fill
    # -----------------------------------------------------------------------

    async def _fill_standard_or_paginated(
        self,
        page: Page,
        config: dict[str, Any],
        generator: AnswerGenerator,
        jd_text: str,
        context: Optional[dict[str, str]],
        user_template: Optional[str],
        post: Optional["PostInfo"] = None,
    ) -> list[dict]:
        selectors = config.get("selectors", {})
        nav = config.get("navigation", {})
        next_btn_sel = nav.get("next_button_selector")
        filled_fields: list[dict] = []
        seen: set[str] = set()
        max_pages = 8
        current_page = 1

        while current_page <= max_pages:
            logger.info("Scanning page %d for question items...", current_page)
            # Wait briefly for items to be present
            try:
                await page.wait_for_selector(selectors["question_selector"], timeout=8_000)
            except Exception:
                logger.debug("No question selector found on current view.")

            items = await page.locator(selectors["item_selector"]).all()
            logger.info("Found %d question block(s) on page %d", len(items), current_page)

            todo: list[dict] = []
            for item in items:
                headings = await item.locator(selectors["question_selector"]).all()
                if not headings:
                    continue
                try:
                    question = (await headings[0].text_content(timeout=1_500) or "").strip()
                except Exception:
                    continue
                if not question or question in seen:
                    continue

                field_type, choices, target_inputs = await self._detect_field_type(page, item, selectors)
                if field_type == "unknown":
                    # Real question with a control we can't drive (file, date, grid)? Show it. Headers/text blocks: ignore.
                    if await item.locator(_CONTROLS).count():
                        seen.add(question)
                        filled_fields.append(_unsupported(question))
                    continue
                seen.add(question)
                todo.append({"item": item, "question": question, "field_type": field_type,
                             "choices": choices, "inputs": target_inputs})

            # Ask the model for every answer on this page at once, then fill in order.
            results = await asyncio.gather(*[
                generator.generate(
                    question=t["question"], field_type=t["field_type"], jd_text=jd_text,
                    context=context, user_template=user_template, choices=t["choices"], post=post,
                ) for t in todo
            ])

            for t, result in zip(todo, results):
                if result.value:
                    try:
                        await self._perform_fill_action(page, t["item"], t["field_type"], result.value, t["inputs"], selectors)
                    except Exception as exc:
                        logger.warning("Error filling %r (%s): %s", t["question"], t["field_type"], exc)
                        result.flagged = True  # the preview must not show an answer the form doesn't have
                        result.note = "I couldn't put this answer in the form. Fix it with /edit or on the site."
                filled_fields.append(_entry(t["question"], t["field_type"], result,
                                            handle={"item": t["item"], "inputs": t["inputs"], "selectors": selectors}))

            # Check for pagination (Next button)
            if next_btn_sel:
                next_btns = await page.locator(next_btn_sel).all()
                visible_next = [b for b in next_btns if await b.is_visible()]
                # Ensure it's not the submit button
                submit_sel = selectors.get("submit_selector")
                is_submit = False
                if visible_next and submit_sel:
                    try:
                        txt = (await visible_next[0].text_content() or "").lower()
                        if "submit" in txt:
                            is_submit = True
                    except Exception:
                        pass

                if visible_next and not is_submit:
                    logger.info("Next page button found. Navigating to page %d...", current_page + 1)
                    await visible_next[0].click()
                    await page.wait_for_timeout(1_000)
                    current_page += 1
                    continue

            # No further pages
            break

        return filled_fields

    # -----------------------------------------------------------------------
    # 2. Conversational (Typeform) Form Fill
    # -----------------------------------------------------------------------

    async def _fill_conversational(
        self,
        page: Page,
        config: dict[str, Any],
        generator: AnswerGenerator,
        jd_text: str,
        context: Optional[dict[str, str]],
        user_template: Optional[str],
        post: Optional["PostInfo"] = None,
    ) -> list[dict]:
        selectors = config.get("selectors", {})
        nav = config.get("navigation", {})
        step_delay = nav.get("step_delay_ms", 500)
        filled_fields: list[dict] = []
        max_steps = 25
        step = 0

        logger.info("Starting conversational form flow...")

        while step < max_steps:
            step += 1
            await page.wait_for_timeout(step_delay)

            # Check if reached submit or thank you
            conf_sel = selectors.get("confirmation_selector")
            if conf_sel and await page.locator(conf_sel).is_visible():
                logger.info("Reached confirmation screen in conversational flow.")
                break

            submit_btn = page.locator(selectors.get("submit_selector", "button:has-text('Submit')")).first
            if await submit_btn.is_visible():
                logger.info("Submit button visible in conversational flow.")
                break

            # Find active question block
            active_blocks = await page.locator(selectors.get("item_selector", "[data-qa='block-wrapper']")).all()
            if not active_blocks:
                break

            target_block = active_blocks[0]
            for b in active_blocks:
                if await b.is_visible():
                    target_block = b
                    break

            headings = await target_block.locator(selectors["question_selector"]).all()
            if not headings:
                break
            question = (await headings[0].text_content() or "").strip()
            if not question:
                break

            # Check if this question was already answered to avoid infinite loops
            if any(f["question"] == question for f in filled_fields):
                # Press Enter or click OK to advance
                ok_btn = target_block.locator(nav.get("next_button_selector", "button:has-text('OK')")).first
                if await ok_btn.is_visible():
                    await ok_btn.click()
                else:
                    await page.keyboard.press("Enter")
                await page.wait_for_timeout(step_delay)
                continue

            field_type, choices, target_inputs = await self._detect_field_type(page, target_block, selectors)
            result = await generator.generate(
                question=question,
                field_type=field_type,
                jd_text=jd_text,
                context=context,
                user_template=user_template,
                choices=choices,
                post=post,
            )

            if result.value:
                try:
                    await self._perform_fill_action(page, target_block, field_type, result.value, target_inputs, selectors)
                except Exception as exc:
                    logger.warning("Error in conversational step: %s", exc)

            filled_fields.append(_entry(question, field_type, result))  # no handle: the step has moved on

            # Advance to next block: click OK button or press Enter
            ok_btns = await target_block.locator(nav.get("next_button_selector", "button:has-text('OK')")).all()
            if ok_btns and await ok_btns[0].is_visible():
                await ok_btns[0].click()
            else:
                await page.keyboard.press("Enter")

            await page.wait_for_timeout(step_delay)

        return filled_fields

    # -----------------------------------------------------------------------
    # Field detection and fill action helpers
    # -----------------------------------------------------------------------

    async def _detect_field_type(
        self,
        page: Page,
        item: Locator,
        selectors: dict[str, str],
    ) -> tuple[str, Optional[list[str]], list[Locator]]:
        short_inputs = await item.locator(selectors.get("short_text_selector", "input[type='text']")).all()
        paras = await item.locator(selectors.get("paragraph_selector", "textarea")).all()
        radios = await item.locator(selectors.get("radio_selector", "[role='radio']")).all()
        checkboxes = await item.locator(selectors.get("checkbox_selector", "[role='checkbox']")).all()
        dropdowns = await item.locator(selectors.get("dropdown_selector", "select")).all()
        dates = await item.locator("input[type='date']").all()

        if dates and await dates[0].is_visible():
            return "date", None, dates[:1]
        if short_inputs and await short_inputs[0].is_visible():
            return "short_text", None, short_inputs[:1]
        elif paras and await paras[0].is_visible():
            return "paragraph", None, paras[:1]
        elif radios and len(radios) > 0:
            choices = await self._extract_choice_labels(radios)
            return "radio", choices, radios
        elif checkboxes and len(checkboxes) > 0:
            choices = await self._extract_choice_labels(checkboxes)
            return "checkbox", choices, checkboxes
        elif dropdowns and len(dropdowns) > 0:
            choices = await self._extract_dropdown_choices(page, item, selectors)
            return "dropdown", choices, dropdowns

        return "unknown", None, []

    async def _extract_choice_labels(self, locators: list[Locator]) -> list[str]:
        choices = []
        for loc in locators:
            val = (
                await loc.get_attribute("data-value")
                or await loc.get_attribute("aria-label")
                or (await loc.text_content())
                or ""
            ).strip()
            if val and val not in choices:
                choices.append(val)
        return choices

    async def _extract_dropdown_choices(self, page: Page, item: Locator, selectors: dict[str, str]) -> list[str]:
        selects = await item.locator("select").all()
        if selects:
            options = await selects[0].locator("option").all()
            choices = []
            for opt in options:
                t = (await opt.text_content() or "").strip()
                if t and t.lower() not in ("choose", "select", ""):
                    choices.append(t)
            if choices:
                return choices

        # Custom combobox / listbox
        listboxes = await item.locator(selectors.get("dropdown_selector", "[role='listbox']")).all()
        if listboxes:
            listbox = listboxes[0]
            try:
                await listbox.click()
                await page.wait_for_timeout(350)
                opt_sel = selectors.get("dropdown_options_selector", "[role='option']")
                options = await page.locator(opt_sel).all()
                choices = []
                for opt in options:
                    t = (await opt.text_content() or "").strip()
                    if t and t.lower() not in ("choose", "select", ""):
                        choices.append(t)
                await page.keyboard.press("Escape")
                await page.wait_for_timeout(200)
                return choices
            except Exception as exc:
                logger.debug("Could not extract choices from listbox: %s", exc)

        return []

    async def _perform_fill_action(
        self,
        page: Page,
        item: Locator,
        field_type: str,
        value: str,
        target_inputs: list[Locator],
        selectors: dict[str, str],
    ) -> None:
        if field_type in ("short_text", "paragraph", "date"):
            for inp in target_inputs:
                await inp.fill(value)
        elif field_type == "radio":
            target_lower = value.strip().lower()
            radios = target_inputs or await item.locator(selectors["radio_selector"]).all()
            for r in radios:
                val = (
                    await r.get_attribute("data-value")
                    or await r.get_attribute("aria-label")
                    or (await r.text_content())
                    or ""
                ).strip().lower()
                if val == target_lower or target_lower in val:
                    await r.click()
                    return
            # never guess: clicking the first option would send an answer the preview didn't show
            raise RuntimeError(f"No option matches {value!r}")
        elif field_type == "checkbox":
            targets = [v.strip().lower() for v in value.split("|") if v.strip()]
            checkboxes = target_inputs or await item.locator(selectors["checkbox_selector"]).all()
            for cb in checkboxes:
                val = (
                    await cb.get_attribute("data-value")
                    or await cb.get_attribute("aria-label")
                    or (await cb.text_content())
                    or ""
                ).strip().lower()
                if any(t == val or t in val for t in targets):
                    await cb.click()
        elif field_type == "dropdown":
            selects = await item.locator("select").all()
            if selects:
                try:
                    await selects[0].select_option(label=value)
                    return
                except Exception:
                    pass
            listboxes = await item.locator(selectors.get("dropdown_selector", "[role='listbox']")).all()
            if listboxes:
                listbox = listboxes[0]
                await listbox.click()
                await page.wait_for_timeout(350)
                opt_sel = selectors.get("dropdown_options_selector", "[role='option']")
                options = await page.locator(opt_sel).all()
                target_lower = value.strip().lower()
                for opt in options:
                    txt = (await opt.text_content() or "").strip()
                    data_val = (await opt.get_attribute("data-value") or "").strip()
                    if txt.lower() == "choose":
                        continue
                    if txt.lower() == target_lower or data_val.lower() == target_lower or target_lower in txt.lower():
                        await opt.click()
                        await page.wait_for_timeout(250)
                        return
                await page.keyboard.press("Escape")

    # -----------------------------------------------------------------------
    # submit & cancel
    # -----------------------------------------------------------------------

    async def submit(self, page: Page, platform_id: str, application_id: int) -> tuple[str, bool]:
        """Click submit, check it really went through, save a screenshot. Returns (receipt_path, confirmed)."""
        config = load_platform_config(platform_id)
        selectors = config.get("selectors", {})
        submit_sel = selectors.get("submit_selector", "button:has-text('Submit')")
        conf_sel = selectors.get("confirmation_selector")

        already_visible = False
        if conf_sel:
            try:
                already_visible = await page.locator(conf_sel).first.is_visible()
            except Exception:
                pass

        submit_btn = page.locator(submit_sel).first
        await submit_btn.scroll_into_view_if_needed()
        before, start_url = await phrases_on(page), page.url
        await submit_btn.click()
        logger.info("Submit clicked for application %d on %s", application_id, platform_id)

        confirmed = await wait_for_confirmation(page, None if already_visible else conf_sel,
                                                before=before, start_url=start_url)
        label = f"receipt_{application_id}" if confirmed else f"unconfirmed_{application_id}"
        receipt_path = await self._screenshot(page, label)
        await page.close()
        logger.info("Receipt saved: %s (confirmed=%s)", receipt_path, confirmed)
        return receipt_path, confirmed

    async def refill(self, page: Page, field: dict, value: str) -> None:
        """Change one answer in the live form (used by /edit)."""
        h = field.get("_handle")
        if not h:
            raise RuntimeError("That answer can't be changed in the live form.")
        await self._perform_fill_action(page, h["item"], field["field_type"], value, h["inputs"], h["selectors"])

    async def cancel(self, page: Page) -> None:
        await page.close()
        logger.info("Page closed (cancelled by user)")

    async def _screenshot(self, page: Page, label: str) -> str:
        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        path = RECEIPTS_DIR / f"{label}_{ts}.png"
        await page.screenshot(path=str(path), full_page=True)
        return str(path)
