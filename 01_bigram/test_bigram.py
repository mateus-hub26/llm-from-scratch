from bigram import encode, decode

print(decode(encode("texto")))

def test_roundtrip():
    texto = "texto"
    assert decode(encode(texto)) == texto
