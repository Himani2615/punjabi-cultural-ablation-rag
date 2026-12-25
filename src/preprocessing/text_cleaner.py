"""
Non-destructive text cleaner and script detector for Punjabi social media text.
Strictly respects Section 3.2.1 of the research paper:
- Preserves native Gurmukhi, Romanized (Punglish), and Code-Mixed forms.
- Avoids forced transliteration or destructive text normalization.
- Removes platform noise, broken unicode sequences, and extra whitespace.
"""

import re
import unicodedata


class PunjabiTextCleaner:
    """Cleans social media text and detects script domain."""

    GURMUKHI_RANGE = (0x0A00, 0x0A7F)

    @classmethod
    def clean_text(cls, text: str) -> str:
        """
        Cleans raw social media text preserving dialectal variation.
        Removes URLs, excessive whitespaces, and broken unicode.
        """
        if not text or not isinstance(text, str):
            return ""

        # Normalize unicode to NFC
        cleaned = unicodedata.normalize("NFC", text)

        # Remove zero-width characters
        cleaned = re.sub(r"[\u200B-\u200D\uFEFF]", "", cleaned)

        # Remove URLs
        cleaned = re.sub(r"https?://\S+|www\.\S+", "", cleaned)

        # Collapse repeated whitespaces
        cleaned = re.sub(r"\s+", " ", cleaned).strip()

        return cleaned

    @classmethod
    def detect_script(cls, text: str) -> str:
        """
        Detects whether an utterance is:
        - 'Gurmukhi'
        - 'Romanized' (Latin characters)
        - 'Code-Mixed' (Contains both Gurmukhi and Latin tokens)
        """
        cleaned = cls.clean_text(text)
        if not cleaned:
            return "Unknown"

        has_gurmukhi = False
        has_latin = False

        for char in cleaned:
            cp = ord(char)
            if cls.GURMUKHI_RANGE[0] <= cp <= cls.GURMUKHI_RANGE[1]:
                has_gurmukhi = True
            elif ("a" <= char.lower() <= "z"):
                has_latin = True

        if has_gurmukhi and has_latin:
            return "Code-Mixed"
        elif has_gurmukhi:
            return "Gurmukhi"
        elif has_latin:
            return "Romanized"
        else:
            return "Other"
