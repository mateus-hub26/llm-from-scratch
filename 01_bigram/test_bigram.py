from bigram import build_vocab

def test_roundtrip():
    encode, decode = build_vocab("abcdefghijklmnopqrstuvwxyz ")
    texto = "texto"
    assert decode(encode(texto)) == texto