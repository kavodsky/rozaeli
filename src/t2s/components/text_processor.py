"""Text preprocessing utilities for TTS synthesis."""

import re
from unicodedata import normalize

from ipa_uk import ipa
from ukrainian_word_stress import Stressifier, StressSymbol


class TextProcessor:
    """Handles text preprocessing for TTS synthesis."""

    def __init__(self) -> None:
        """Initialize the text processor with a stress marker."""
        self._stressify = Stressifier()

    def split_to_parts(self, text: str) -> list[str]:
        """
        Split text into parts by sentence boundaries.
        
        Matches the original app.py implementation.

        Args:
            text: Input text

        Returns:
            List of text parts
        """
        split_symbols = '.?!:'
        parts = ['']
        index = 0
        for s in text:
            parts[index] += s
            if s in split_symbols and len(parts[index]) > 150:
                index += 1
                parts.append('')
        return parts

    def preprocess_text(self, text: str) -> str:
        """
        Preprocess text for TTS synthesis.
        
        Matches the original app.py implementation:
        1. Remove quotes
        2. Replace + with stress symbol
        3. Normalize unicode
        4. Normalize dashes
        5. Convert to IPA with stress marking

        Args:
            text: Input text

        Returns:
            Preprocessed IPA text
        """
        # Remove quotes
        text = text.replace('"', '')
        # Replace + with stress symbol (for manual stress marking)
        text = text.replace('+', StressSymbol.CombiningAcuteAccent)
        # Normalize unicode
        text = normalize('NFKC', text)
        # Normalize dashes
        text = re.sub(r'[᠆‐‑‒–—―⁻₋−⸺⸻]', '-', text)
        text = re.sub(r' - ', ': ', text)
        # Convert to IPA with stress marking
        ipa_text = ipa(self._stressify(text))
        return ipa_text
