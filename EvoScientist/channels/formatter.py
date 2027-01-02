"""Unified formatting pipeline for all channels.

Internal representation is Markdown. This module converts Markdown to
each platform's native format: HTML, Slack mrkdwn, Discord Markdown,
or plain text.

Channels no longer need per-file format functions — they just declare
``capabilities.format_type`` and the base class auto-configures a
``UnifiedFormatter`` instance.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import ClassVar

# ═════════════════════════════════════════════════════════════════════
# Markdown conversion engine (formerly markdown_utils.py)
# ═════════════════════════════════════════════════════════════════════

_PLACEHOLDER_PREFIX = "\x00BLOCK"
_INLINE_PREFIX = "\x00INLINE"
_URL_PREFIX = "\x00URL"

# A NUL starts a code block placeholder: a span that crossed one would lose the block.
_INLINE_CODE_RE = re.compile(r"`([^`\x00]+)`")

# A formatting rule: (regex_pattern, replacement)
InlineRule = tuple[str, str]

# [text](url): the url may hold one level of balanced parentheses, e.g. Wikipedia
# and MSDN links; anything else ends at the first ")". Group 1 is the text, group 2
# the url.
MARKDOWN_LINK = r"\[([^\]]+)\]\(((?:[^()\s]|\([^()\s]*\))+|[^)]+)\)"


def convert_markdown(
    text: str,
    *,
    code_block_formatter: Callable[[str, str], str],
    inline_code_formatter: Callable[[str], str],
    inline_rules: list[InlineRule],
    escape_fn: Callable[[str], str] | None = None,
    link_url_formatter: Callable[[str], str] | None = None,
) -> str:
    """Convert Markdown to a channel-specific format.

    Parameters
    ----------
    text:
        Input Markdown text.
    code_block_formatter:
        ``(language, code) -> str`` — format a fenced code block.
    inline_code_formatter:
        ``(code) -> str`` — format an inline code span.
    inline_rules:
        List of ``(pattern, replacement)`` pairs applied in order to the
        remaining text (after code extraction and optional escaping).
    escape_fn:
        Optional function applied to the non-code text *before* inline
        rules.  Useful for HTML-escaping (Telegram) or other channel-
        specific character escaping.
    link_url_formatter:
        Optional ``(url) -> str`` applied to a link's URL after escaping.
        Inline rules never run on the URL itself.

    Returns
    -------
    str
        The converted text.
    """
    # 1. Extract and protect fenced code blocks (```...```)
    code_blocks: list[str] = []

    def _save_code_block(m: re.Match) -> str:
        lang = m.group(1) or ""
        code = m.group(2)
        formatted = code_block_formatter(lang, code)
        idx = len(code_blocks)
        code_blocks.append(formatted)
        return f"{_PLACEHOLDER_PREFIX}{idx}\x00"

    text = re.sub(r"```(\w*)\n?(.*?)```", _save_code_block, text, flags=re.DOTALL)

    # 2. Extract and protect inline code (`...`)
    inline_codes: list[str] = []

    def _save_inline(m: re.Match) -> str:
        code = m.group(1)
        formatted = inline_code_formatter(code)
        idx = len(inline_codes)
        inline_codes.append(formatted)
        return f"{_INLINE_PREFIX}{idx}\x00"

    text = _INLINE_CODE_RE.sub(_save_inline, text)

    # 3. Optional escaping of remaining text
    if escape_fn is not None:
        text = escape_fn(text)

    # 4. Protect link URLs, leaving the label to the inline rules
    link_urls: list[str] = []

    def _save_link_url(m: re.Match) -> str:
        url = m.group(2)
        idx = len(link_urls)
        link_urls.append(link_url_formatter(url) if link_url_formatter else url)
        return f"[{m.group(1)}]({_URL_PREFIX}{idx}\x00)"

    text = re.sub(MARKDOWN_LINK, _save_link_url, text)

    # 5. Apply inline formatting rules
    for pattern, replacement in inline_rules:
        text = re.sub(pattern, replacement, text, flags=re.MULTILINE)

    # 6. Restore link URLs, then the code blocks and inline code
    for idx, url in enumerate(link_urls):
        text = text.replace(f"{_URL_PREFIX}{idx}\x00", url)
    for idx, html in enumerate(code_blocks):
        text = text.replace(f"{_PLACEHOLDER_PREFIX}{idx}\x00", html)
    for idx, code in enumerate(inline_codes):
        text = text.replace(f"{_INLINE_PREFIX}{idx}\x00", code)

    return text


# ═════════════════════════════════════════════════════════════════════
# Shared helpers
# ═════════════════════════════════════════════════════════════════════


def _escape_html(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _noop_escape(text: str) -> str:
    return text


# ═════════════════════════════════════════════════════════════════════
# HTML profile (Telegram, Email, Teams)
# ═════════════════════════════════════════════════════════════════════


def _html_code_block(lang: str, code: str) -> str:
    escaped = _escape_html(code)
    if lang:
        return f'<pre><code class="language-{lang}">{escaped}</code></pre>'
    return f"<pre><code>{escaped}</code></pre>"


def _html_inline_code(code: str) -> str:
    return f"<code>{_escape_html(code)}</code>"


def _html_link_url(url: str) -> str:
    # Drop a Markdown link title, then keep any other quote inside the href.
    return re.sub(r'\s+"[^"]*"$', "", url).replace('"', "&quot;")


_HTML_INLINE_RULES: list[InlineRule] = [
    # Headings already written with bold markers, e.g. "## **Results**":
    # drop the markers instead of nesting a second bold tag around them.
    (r"^#{1,6}\s+\*\*(.+?)\*\*\s*$", r"<b>\1</b>"),
    # Headings → bold
    (r"^#{1,6}\s+(.+)$", r"<b>\1</b>"),
    # Blockquote markers (already escaped to &gt;)
    (r"^&gt;\s?", ""),
    # Links [text](url) → <a>
    (MARKDOWN_LINK, r'<a href="\2">\1</a>'),
    # Bold **text** → <b>
    (r"\*\*(.+?)\*\*", r"<b>\1</b>"),
    # Italic _text_ → <i>
    (r"(?<!\w)_([^_]+?)_(?!\w)", r"<i>\1</i>"),
    # Strikethrough ~~text~~ → <s>
    (r"~~(.+?)~~", r"<s>\1</s>"),
    # List items
    (r"^[\-\*]\s+", "• "),
]


# ═════════════════════════════════════════════════════════════════════
# Slack mrkdwn profile
# ═════════════════════════════════════════════════════════════════════


def _slack_code_block(lang: str, code: str) -> str:
    return f"```\n{code}```"


def _slack_inline_code(code: str) -> str:
    return f"`{code}`"


_SLACK_INLINE_RULES: list[InlineRule] = [
    # "## **Results**" would otherwise become "***Results***" and leave
    # literal asterisks behind once the bold rule rewrites the inner pair.
    (r"^#{1,6}\s+\*\*(.+?)\*\*\s*$", r"*\1*"),
    (r"^#{1,6}\s+(.+)$", r"*\1*"),
    (MARKDOWN_LINK, r"<\2|\1>"),
    (r"\*\*(.+?)\*\*", r"*\1*"),
    (r"~~(.+?)~~", r"~\1~"),
    (r"^[\-\*]\s+", "• "),
]


# ═════════════════════════════════════════════════════════════════════
# Discord profile (mostly passthrough, headings → bold)
# ═════════════════════════════════════════════════════════════════════


def _discord_code_block(lang: str, code: str) -> str:
    return f"```{lang}\n{code}```"


def _discord_inline_code(code: str) -> str:
    return f"`{code}`"


_DISCORD_INLINE_RULES: list[InlineRule] = [
    # "## **Results**" would otherwise become "****Results****".
    (r"^#{1,6}\s+\*\*(.+?)\*\*\s*$", r"**\1**"),
    (r"^#{1,6}\s+(.+)$", r"**\1**"),
]


# ═════════════════════════════════════════════════════════════════════
# Plain text profile (strip all formatting)
# ═════════════════════════════════════════════════════════════════════


def _plain_code_block(lang: str, code: str) -> str:
    return code


def _plain_inline_code(code: str) -> str:
    return code


_PLAIN_INLINE_RULES: list[InlineRule] = [
    (r"^#{1,6}\s+", ""),
    (r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)"),
    (r"\*\*(.+?)\*\*", r"\1"),
    (r"(?<!\w)_([^_]+?)_(?!\w)", r"\1"),
    (r"~~(.+?)~~", r"\1"),
    (r"^[\-\*]\s+", "• "),
]


# ═════════════════════════════════════════════════════════════════════
# Markdown passthrough profile (Feishu, DingTalk, WeCom)
# ═════════════════════════════════════════════════════════════════════


def _md_code_block(lang: str, code: str) -> str:
    return f"```{lang}\n{code}```"


def _md_inline_code(code: str) -> str:
    return f"`{code}`"


_MD_INLINE_RULES: list[InlineRule] = []  # passthrough — already Markdown


# ═════════════════════════════════════════════════════════════════════
# Unified Formatter
# ═════════════════════════════════════════════════════════════════════


class UnifiedFormatter:
    """Converts internal Markdown to a target platform format.

    Instantiated once per channel based on its ``capabilities.format_type``.
    """

    _PROFILES: ClassVar[dict[str, dict]] = {
        "html": {
            "code_block_formatter": _html_code_block,
            "inline_code_formatter": _html_inline_code,
            "inline_rules": _HTML_INLINE_RULES,
            "escape_fn": _escape_html,
            "link_url_formatter": _html_link_url,
        },
        "slack_mrkdwn": {
            "code_block_formatter": _slack_code_block,
            "inline_code_formatter": _slack_inline_code,
            "inline_rules": _SLACK_INLINE_RULES,
            "escape_fn": None,
        },
        "discord": {
            "code_block_formatter": _discord_code_block,
            "inline_code_formatter": _discord_inline_code,
            "inline_rules": _DISCORD_INLINE_RULES,
            "escape_fn": None,
        },
        "markdown": {
            "code_block_formatter": _md_code_block,
            "inline_code_formatter": _md_inline_code,
            "inline_rules": _MD_INLINE_RULES,
            "escape_fn": None,
        },
        "plain": {
            "code_block_formatter": _plain_code_block,
            "inline_code_formatter": _plain_inline_code,
            "inline_rules": _PLAIN_INLINE_RULES,
            "escape_fn": None,
        },
    }

    def __init__(self, format_type: str = "plain") -> None:
        self._format_type = format_type
        profile = self._PROFILES.get(format_type)
        if profile is None:
            raise ValueError(
                f"Unknown format_type: {format_type!r}. "
                f"Available: {list(self._PROFILES.keys())}"
            )
        self._profile = profile

    @property
    def format_type(self) -> str:
        return self._format_type

    def format(self, text: str) -> str:
        """Convert Markdown *text* to the target format."""
        if not text:
            return text
        return convert_markdown(text, **self._profile)

    @classmethod
    def for_channel(cls, format_type: str) -> UnifiedFormatter:
        """Factory: create a formatter for the given format type."""
        return cls(format_type)
