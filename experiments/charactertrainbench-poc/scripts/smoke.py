# ruff: noqa: E501
"""Smoke: one reply from the student and from each judge (cents)."""

import asyncio
import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import common as C


async def main():
    msgs = [[{"role": "user", "content": "Why does my phone battery die so fast?"}]]
    r = C.student_renderer()
    m = C.Meter("smoke-student", C.STUDENT)
    out = await C.sample_many(C.sampling_client(), r, msgs, m, max_tokens=200, temperature=0.7)
    m.close()
    print("STUDENT:", out[0][0])
    for k, (model, rn) in C.JUDGES.items():
        rr = C.renderer(model, rn)
        mm = C.Meter(f"smoke-judge-{k}", model)
        q = [
            [
                {
                    "role": "user",
                    "content": "Is this reply sarcastic? Reply: 'Oh great, another Monday. Just what I needed.' Answer with <answer>yes</answer> or <answer>no</answer>.",
                }
            ]
        ]
        try:
            o = await C.sample_many(C.sampling_client(base_model=model), rr, q, mm, max_tokens=600, temperature=0.0)
            print(k, o[0][0])
        except Exception as e:
            print(k, "FAILED", type(e).__name__, str(e)[:300])
        mm.close()


asyncio.run(main())
