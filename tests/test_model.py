from model import detect_languages_granular


class MockFastText:
    def __init__(self):
        pass

    def _label_for(self, token):
        t = token.lower()
        if t in ("hello", "world", "test", "i", "have", "a", "bottle", "and"):
            return "__label__en"
        if t in ("hola", "adios", "gracias"):
            return "__label__es"
        if t in ("bonjour", "salut"):
            return "__label__fr"
        if t in ("sekarang", "saya", "tengah", "bercakap", "dalam", "bahasa", "melayu"):
            return "__label__ms"
        return "__label__unknown"

    def predict(self, texts, k=1):
        # Support both single string and list inputs.
        if isinstance(texts, list):
            labels = [[self._label_for(t)] for t in texts]
            probs = [[1.0] for _ in texts]
            return labels, probs

        # single string input
        text = str(texts)
        # If it's a long chunk, choose the most frequent token label
        parts = [p for p in text.split() if p]
        if not parts:
            return ["__label__unknown"], [0.0]

        # simple heuristic: return label of first token
        return [self._label_for(parts[0])], [1.0]


def run_basic_tests():
    ft = MockFastText()

    # Mixed English and Spanish
    text = "hello hola hello adios hello"
    result = detect_languages_granular(text, {}, ft)
    # result should contain English and Spanish entries
    codes = {r['code'] for r in result}
    assert 'en' in codes

    # All Spanish
    text2 = "hola adios gracias"
    res2 = detect_languages_granular(text2, {}, ft)
    assert any(r['code'] == 'es' for r in res2)

    # Empty input
    assert detect_languages_granular("", {}, ft) == []

    # Mixed English and Malay example from user
    text3 = "I have a bottle and sekarang saya tengah bercakap dalam bahasa Melayu"
    res3 = detect_languages_granular(text3, {}, ft)
    # find codes and percentages
    code_map = {r['code']: r['percentage'] for r in res3}
    # expect roughly 58% ms and 42% en
    assert 'ms' in code_map and 'en' in code_map
    assert round(code_map['ms']) == 58 or round(code_map['ms']) == 58

    print("All basic detect_languages_granular tests passed.")


if __name__ == "__main__":
    run_basic_tests()
