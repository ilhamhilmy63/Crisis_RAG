import re
from deep_translator import GoogleTranslator

def detect_and_translate_to_english(text: str) -> tuple[str, str]:
    """
    Detects if the text is Arabic, Farsi, or defaults to English,
    and returns the translated text in English along with the detected language code.
    """
    # Simple heuristic checks for Arabic script range
    arabic_pattern = re.compile(r'[\u0600-\u06FF]')
    # Farsi specific characters (Pe, Che, Zhe, Gaf)
    farsi_specific_chars = re.compile(r'[پچژگ]')
    
    has_arabic_script = bool(arabic_pattern.search(text))
    has_farsi_chars = bool(farsi_specific_chars.search(text))
    
    if has_farsi_chars:
        detected_lang = "fa"
    elif has_arabic_script:
        detected_lang = "ar"
    else:
        # Default to English
        return text, "en"
    
    try:
        translated_text = GoogleTranslator(source=detected_lang, target='en').translate(text)
        return translated_text, detected_lang
    except Exception as e:
        print(f"Translation error to English: {e}")
        return text, "en"

def translate_to_language(text: str, target_lang: str) -> str:
    """
    Translates text from English to the target language.
    If target is 'en', returns text as-is.
    """
    if target_lang == "en":
        return text
    
    try:
        translated_text = GoogleTranslator(source='en', target=target_lang).translate(text)
        return translated_text
    except Exception as e:
        print(f"Translation error to {target_lang}: {e}")
        return text
