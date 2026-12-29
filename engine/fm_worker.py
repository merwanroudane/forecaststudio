"""Runs one ready-made model in a process of its own and closes: python fm_worker.py job.pkl out.npz
The process ends itself when the free memory of the computer falls below the reserve.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import os
import pickle
import sys
import threading
import time


def watch(reserve):
    import psutil
    while True:
        if psutil.virtual_memory().available < reserve * 2 ** 20:
            os._exit(77)
        time.sleep(.15)


def main(job, out):
    with open(job, "rb") as f:                                                 # written by the app itself a moment ago
        J = pickle.load(f)
    threading.Thread(target=watch, args=(J["reserve"],), daemon=True).start()
    if not J["download"]:
        os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    import numpy as np
    import torch
    torch.set_num_threads(2)
    dt = {"half": torch.bfloat16, "full": torch.float32}[J["dtype"]]
    R, bs = [], J["batch"]
    with torch.inference_mode():
        if J["kind"] == "timesfm":
            import timesfm
            m = timesfm.TimesFM_2p5_200M_torch.from_pretrained(J["id"], torch_compile=False)
            L = max(len(q["y"]) for q in J["ctx"])
            H = max(q["H"] for q in J["ctx"])
            m.compile(timesfm.ForecastConfig(max_context=min(max(32, -(-L // 32) * 32), 16384), max_horizon=max(128, -(-H // 128) * 128), normalize_inputs=True, use_continuous_quantile_head=True, force_flip_invariance=True, infer_is_positive=J["pos"], fix_quantile_crossing=True, per_core_batch_size=1))
            for q in J["ctx"]:
                a, b = m.forecast(horizon=q["H"], inputs=[np.asarray(q["y"], np.float32)])
                R.append((np.asarray(a[0], float), np.asarray(b[0][:, 1:], float)))
        else:
            from chronos import BaseChronosPipeline
            m = BaseChronosPipeline.from_pretrained(J["id"], device_map="cpu", dtype=dt)
            tau = J["taus"]
            for i in range(0, len(J["ctx"]), bs):
                for q in J["ctx"][i:i + bs]:
                    y = torch.tensor(np.asarray(q["y"], np.float32))
                    if J["kind"] == "chronos2":
                        d = {"target": y.numpy()}
                        if q.get("X") is not None:
                            d["past_covariates"] = {f"x{j}": np.asarray(q["X"][:, j], np.float32) for j in range(q["X"].shape[1])}
                            if q.get("Xf") is not None:
                                d["future_covariates"] = {f"x{j}": np.asarray(q["Xf"][:, j], np.float32) for j in range(q["Xf"].shape[1])}
                        z, a = m.predict_quantiles([d], prediction_length=q["H"], quantile_levels=tau)
                        z, a = z[0][0], a[0][0]
                    else:
                        z, a = m.predict_quantiles(y[None], prediction_length=q["H"], quantile_levels=tau, **({"num_samples": J["samples"]} if J["kind"] == "t5" else {}))
                        z, a = z[0], a[0]
                    R.append((a.float().numpy().astype(float), z.float().numpy().astype(float)))
    import psutil
    pk = getattr(psutil.Process().memory_info(), "peak_wset", psutil.Process().memory_info().rss)
    np.savez(out, peak=pk / 2 ** 20, **{f"m{i}": r[0] for i, r in enumerate(R)}, **{f"q{i}": r[1] for i, r in enumerate(R)})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
