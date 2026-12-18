# /// script
# requires-python = ">=3.12"
# dependencies = ["mlx-vlm==0.8.2"]
# ///
"""Tiny-weight reference fixture for Granite Docling v2's chained MTP heads.

Runs mlx-vlm 0.8.2's GraniteDoclingMTPDraftModel on the CPU in float32. The target is the tiny model of
generate_model_fixture.py (same configuration, same weights), and the drafter has three heads with
deterministic synthetic weights. The run is scripted:

  1. the prompt (two pages, coarse path) goes through the target, and the drafter commits its hidden states
     with the target's first token;
  2. each round verifies the drafts with the target, accepts a scripted number of them (all, some or none),
     commits the verified rows with the target's token after them, and drafts again. One round asks for a
     smaller block, so the next commit drafts with fewer heads while all heads still take the verified rows.

For every commit the fixture records what the drafter received (the target's normalized hidden rows, the tokens
they predicted, the draft depth) and what it produced: the logits of every head that drafted, before the
argmax, and the draft tokens.

  mtp/config.json             the drafter configuration, in the bundle format
  mtp/model.safetensors       the synthetic head weights, under the bundle's key names (layers.N.*)
  mtp-reference.safetensors   commit_<r>_hidden / _tokens, commit_<r>_logits, commit_<r>_drafts
  mtp-reference.json          provenance and the script

Usage: generate_mtp_fixture.py --output DIR   (DIR also holds generate_model_fixture.py's output)
"""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_unflatten

import generate_model_fixture as base
from mlx_vlm.models.granite_docling import Model, ModelConfig
from mlx_vlm.speculative.drafters.granite_docling_mtp import GraniteDoclingMTPDraftModel
from mlx_vlm.speculative.drafters.granite_docling_mtp import ModelConfig as MTPConfig

HEADS = 3
# (accepted drafts, block size asked for the next drafts). Block 4 drafts 3 tokens; block 2 drafts 1. A block
# asked for in round r sets the depth of the commit that ends round r + 1, so after the (0, 2) round one round
# drafts one token and the round after it can accept at most one.
ROUNDS = [(3, 4), (1, 4), (0, 2), (1, 4), (1, 4), (2, 4), (0, 4), (3, 4)]


def mtp_config():
    text = dict(base.CONFIG["text_config"], num_mtp_layers=HEADS)
    return {"block_size": 4, "model_type": "granite_docling_mtp", "text_config": text, "tie_word_embeddings": True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    out = Path(ap.parse_args().output)
    mx.set_default_device(mx.cpu)

    config = ModelConfig.from_dict(json.loads(json.dumps(base.CONFIG)))
    target = Model(config)
    target.update(tree_unflatten(base.synthetic_weights(target)))  # seed 0, as in model-weights.safetensors
    for layer in target.vision_model.encoder.layers:
        layer.mlp.activation_fn = base.tanh32_gelu
    mx.eval(target.parameters())

    draft_json = mtp_config()
    drafter = GraniteDoclingMTPDraftModel(MTPConfig.from_dict(json.loads(json.dumps(draft_json))))
    head_weights = base.synthetic_weights(drafter, seed=2)
    drafter.update(tree_unflatten(head_weights))
    mx.eval(drafter.parameters())
    drafter.bind(target)
    drafter.reset(target)

    # Record every commit: wrap _commit for its inputs and _sample for the head logits.
    commits = []
    sample = drafter._sample
    commit = drafter._commit

    def recording_sample(hidden, sampler, greedy):
        commits[-1]["logits"].append(drafter._lm_head_fn(hidden)[0, -1])
        return sample(hidden, sampler, greedy)

    def recording_commit(seq, tokens, hidden, sampler, greedy):
        commits.append({"tokens": tokens, "hidden": hidden, "depth": seq.draft_depth, "logits": []})
        commit(seq, tokens, hidden, sampler, greedy)
        commits[-1]["drafts"] = seq.draft_tokens

    drafter._sample = recording_sample
    drafter._commit = recording_commit

    lm = target.language_model
    vc = config.vision_config
    coarse_n = ((vc.image_size // vc.patch_size) // vc.scale_factor) ** 2
    ids = base.prompt([(1, 2), (1, 1)], [coarse_n] * 2)
    rng = base.np.random.default_rng(1)
    tiles = rng.uniform(-1.8, 2.1, (4, vc.image_size, vc.image_size, 3)).astype(base.np.float16).astype(base.np.float32)
    pixels = mx.array(tiles.transpose(0, 3, 1, 2)[None])

    cache = lm.make_cache()
    features = target.get_input_embeddings(mx.array([ids]), pixels)
    first = lm(
        mx.array([ids]), inputs_embeds=features.inputs_embeds, cache=cache,
        deepstack_visual_embeds=features.deepstack_visual_embeds, return_hidden=True)
    bonus = first_token = int(mx.argmax(first.logits[0, -1]).item())
    drafter.prefill_from_target_hidden(mx.array([ids]), first.hidden_states[0], bonus, None, greedy=True)

    block = 4
    script = []
    for accepted, next_block in ROUNDS:
        drafts = drafter.draft_block(bonus, None, None, block, None, greedy=True)
        k = drafts.shape[1]
        assert accepted <= k, (accepted, k)
        verify = lm(mx.concatenate([mx.array([[bonus]]), drafts], axis=1), cache=cache, return_hidden=True)
        target_tokens = mx.argmax(verify.logits[0], axis=-1).tolist()
        for c in cache:
            c.trim(k - accepted)  # the rows of the rejected drafts
        bonus = target_tokens[accepted]
        new_tokens = drafts[0, :accepted].tolist() + [bonus]
        drafter.accept_verified_tokens(verify.hidden_states[0], drafts, accepted, new_tokens, None, greedy=True)
        script.append({"drafted": drafts[0].tolist(), "accepted": accepted, "bonus": bonus, "block": block})
        block = next_block

    arrays = {}
    for r, c in enumerate(commits):
        arrays[f"commit_{r}_tokens"] = c["tokens"][0].astype(mx.int32)
        arrays[f"commit_{r}_hidden"] = c["hidden"][0].astype(mx.float32)
        arrays[f"commit_{r}_logits"] = mx.stack(c["logits"])
        arrays[f"commit_{r}_drafts"] = c["drafts"][0].astype(mx.int32)

    (out / "mtp").mkdir(parents=True, exist_ok=True)
    (out / "mtp" / "config.json").write_text(json.dumps(draft_json, indent=1) + "\n")
    mx.save_safetensors(
        str(out / "mtp" / "model.safetensors"), {k: v.astype(mx.float16) for k, v in head_weights},
        metadata={"format": "mlx"})
    mx.save_safetensors(str(out / "mtp-reference.safetensors"), arrays)
    meta = {
        "generator": Path(__file__).name,
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "reference": f"mlx-vlm {version('mlx-vlm')}, mlx {version('mlx')}, CPU float32",
        "target": "generate_model_fixture.py's configuration and weights (seed 0); head weights seed 2",
        "prompt_ids": ids,
        "first_token": first_token,
        "commits": [{"depth": c["depth"], "rows": c["tokens"].shape[1], "heads_drafted": len(c["logits"])}
                    for c in commits],
        "rounds": script,
    }
    (out / "mtp-reference.json").write_text(json.dumps(meta, indent=1) + "\n")
    for k, v in sorted(arrays.items()):
        print(f"{k:22s} {v.dtype} {v.shape}")
    print(json.dumps(meta["commits"]))
    print(json.dumps(script))


if __name__ == "__main__":
    main()
