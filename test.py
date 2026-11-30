"""Evaluate the released VPFEM E18 checkpoint on all eight GenImage test subsets."""
import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path
from config import CKPT, MAN_SHA, WEIGHT_SHA, SCORES

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path, help="GenImage test split JSON")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", required=True, type=Path, help="New result JSON file")
    parser.add_argument("--checkpoint", type=Path, default=CKPT, help="Exact E18 checkpoint")
    parser.add_argument("--old-root", type=Path, help="Archived prefix to replace")
    parser.add_argument("--new-root", type=Path, help="Local replacement prefix")
    parser.add_argument("--data-root", type=Path, help="Image root for a portable test split")
    parser.add_argument("--split-sha256", help="Expected SHA256 for a portable test split")
    args = parser.parse_args()
    if bool(args.old_root) != bool(args.new_root):
        parser.error("--old-root and --new-root must be used together")
    if bool(args.data_root) != bool(args.split_sha256):
        parser.error("--data-root and --split-sha256 must be used together")
    if args.data_root and args.old_root:
        parser.error("Use one path mapping mode")
    if args.output.exists():
        parser.error("Choose a new --output file")
    return args

def main():
    args = parse_args()
    import torch
    from gi8_split import standard_groups, portable_groups
    from loader import Images, seed_all
    from model import load_e18
    if args.data_root:
        groups = portable_groups(args.manifest, args.data_root, args.split_sha256)
    else:
        groups = standard_groups(args.manifest, args.old_root, args.new_root)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    detector = load_e18(args.checkpoint, device=args.device)
    results = {}
    with torch.inference_mode():
        for group, rows in groups.items():
            seed_all(int.from_bytes(hashlib.sha256(("42|" + group + "|None").encode()).digest()[:4], "little"))
            dl = torch.utils.data.DataLoader(
                Images(rows), batch_size=48, num_workers=2, shuffle=False, drop_last=False,
                pin_memory=args.device == "cuda", generator=torch.Generator().manual_seed(10041))
            n, correct = [0, 0], [0, 0]
            for x, y in dl:
                logits = detector(x.to(args.device, non_blocking=True)).flatten()
                if not torch.isfinite(logits).all():
                    raise ValueError("Nonfinite logit")
                pred = (1 - logits.sigmoid() >= .5).cpu()
                for label in (0, 1):
                    mask = y == label
                    n[label] += int(mask.sum())
                    correct[label] += int(((pred == y) & mask).sum())
            total = SCORES[group][1]
            if n != [total // 2, total // 2]:
                raise ValueError(f"Incomplete class counts for {group}: {n}")
            results[group] = dict(N=sum(n), correct=sum(correct), N_real=n[0], N_fake=n[1],
                                  correct_real=correct[0], correct_fake=correct[1],
                                  ACC_pct=100 * sum(correct) / sum(n))
            print(group, results[group], flush=True)
    if set(results) != set(SCORES):
        raise ValueError("Incomplete GenImage coverage")
    acc = {g: Fraction(100 * r["correct"], r["N"]) for g, r in results.items()}
    ok = all((r["correct"], r["N"]) == SCORES[g] for g, r in results.items())
    report = dict(groups=results, mean8_pct=float(sum(acc.values()) / 8),
                  unseen7_pct=float(sum(v for g, v in acc.items() if g != "SD1.4") / 7),
                  checkpoint_sha256=WEIGHT_SHA, manifest_sha256=args.split_sha256 or MAN_SHA,
                  status="MATCH_ALL_8_COUNTS" if ok else "COUNT_MISMATCH")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2)
    print(json.dumps(report), flush=True)
    return 0 if ok else 2

if __name__ == "__main__":
    raise SystemExit(main())
