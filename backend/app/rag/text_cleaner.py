import re


def clean_text(text: str) -> str:
    """
    Normalize extracted document text.

    Preserves paragraph boundaries and avoids
    aggressively modifying the original content.
    """

    if not isinstance(text, str):
        raise TypeError("text must be a string")

    # Remove null characters.
    text = text.replace("\x00", " ")

    # Normalize line endings.
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Normalize non-breaking spaces.
    text = text.replace("\u00a0", " ")

    # Join words split by a line-ending hyphen.
    text = re.sub(
        r"(?<=\w)-\n(?=\w)",
        "",
        text
    )

    # Normalize whitespace within each line.
    lines = [
        re.sub(r"[\t\f\v ]+", " ", line).strip()
        for line in text.split("\n")
    ]

    text = "\n".join(lines)

    # Reduce excessive blank lines.
    text = re.sub(
        r"\n{3,}",
        "\n\n",
        text
    )

    return text.strip()