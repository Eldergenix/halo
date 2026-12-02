"""Muse-Glimmer-30B scales its logits by ``output_multiplier`` before the softcap; the chunked head paths must too."""

import pytest
import transformers

from halo.models import head_transform
from halo.models.head_transform import MuseGlimmerHeadTransform, resolve_head_transform_spec, verify_head_transform

# The release's head values (meta-models/Muse-Glimmer-30B config.json), on a tiny tower.
_RELEASE_MULTIPLIER, _RELEASE_SOFTCAP = 0.19611613513818404, 20.0
_TINY_TEXT = {
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "vocab_size": 256,
    "output_multiplier": _RELEASE_MULTIPLIER,
    "final_logit_softcapping": _RELEASE_SOFTCAP,
}
_CLASS = transformers.MuseGlimmerForConditionalGeneration


def _config():
    return transformers.MuseGlimmerConfig(text_config=dict(_TINY_TEXT))


def test_the_declared_head_matches_the_family_forward():
    assert resolve_head_transform_spec(_CLASS) is MuseGlimmerHeadTransform
    declared = verify_head_transform(_CLASS, _config())
    assert (declared.logit_scale, declared.softcap) == (_RELEASE_MULTIPLIER, _RELEASE_SOFTCAP)


def test_the_softcap_alone_is_refused(monkeypatch):
    monkeypatch.delitem(head_transform._HEAD_TRANSFORM_SPEC_MAP, "MuseGlimmerForConditionalGeneration")
    with pytest.raises(ValueError, match="beyond what is declared"):
        verify_head_transform(_CLASS, _config())
