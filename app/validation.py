MAX_TEXT_LENGTH = 500

def is_valid_text(text):
    if not isinstance(text, str):
        return False

    if not text.strip():
        return False

    if len(text) > MAX_TEXT_LENGTH:
        return False

    if not any(char.isalpha() for char in text):
        return False

    return True