import pytest
from cryptography.exceptions import InvalidTag

from crypto.aes_gcm import AESGCMCipher
from crypto.classical_crypto import Ed25519Signature, X25519KeyExchange

MESSAGE = b"FLOW_ID=17; PRIORITY=HIGH; LATENCY=1ms"
TAMPERED = b"FLOW_ID=17; PRIORITY=LOW; LATENCY=1ms"


def test_aes_gcm_roundtrip_and_tampering():
    cipher = AESGCMCipher(b"k" * 32)
    nonce, ciphertext = cipher.encrypt(MESSAGE, b"header")
    assert cipher.decrypt(nonce, ciphertext, b"header") == MESSAGE
    with pytest.raises(InvalidTag):
        cipher.decrypt(nonce, ciphertext, b"other")
    with pytest.raises(ValueError):
        AESGCMCipher(b"short")


def test_x25519_shared_secret():
    a_public, a_private = X25519KeyExchange.generate_keypair()
    b_public, b_private = X25519KeyExchange.generate_keypair()
    assert X25519KeyExchange.derive_shared_secret(
        a_private, b_public
    ) == X25519KeyExchange.derive_shared_secret(b_private, a_public)


def test_ed25519_rejects_tampering():
    public, private = Ed25519Signature.generate_keypair()
    signature = Ed25519Signature.sign(private, MESSAGE)
    assert Ed25519Signature.verify(public, MESSAGE, signature)
    assert not Ed25519Signature.verify(public, TAMPERED, signature)


def test_pqc_secure_channel():
    pytest.importorskip("oqs")
    from crypto.secure_channel import SecureChannel

    a, b = SecureChannel(), SecureChannel()
    a.initialize()
    b.initialize()

    ciphertext, b_secret = b.establish_session(a.public_key)
    assert a.receive_session(ciphertext) == b_secret
    assert len(a.public_key) == 1184 and len(ciphertext) == 1088

    nonce, encrypted = a.encrypt(MESSAGE)
    assert b.decrypt(nonce, encrypted) == MESSAGE

    signature = a.sign_control_message(MESSAGE)
    assert b.verify_control_message(MESSAGE, signature, a.dsa_public_key)
    assert not b.verify_control_message(TAMPERED, signature, a.dsa_public_key)
