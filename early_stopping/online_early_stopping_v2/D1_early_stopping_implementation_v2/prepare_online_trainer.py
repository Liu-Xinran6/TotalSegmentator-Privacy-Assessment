"""Create an independent online trainer from the existing D1 PoC train.py."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def build_source(src):
    def replace_once(old, new):
        nonlocal src
        if src.count(old) != 1:
            raise ValueError('Unexpected base trainer structure: ' + old.splitlines()[0])
        src = src.replace(old, new, 1)

    replace_once('import os\n', 'import os\nimport shutil\n')
    replace_once('sys.path.insert(0, str(Path(__file__).resolve().parent))',
                 'from early_stopping import EarlyStopping, load_validation_protocol\n'
                 'sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code_torch21"))')
    replace_once('    return p.parse_args()',
                 '    p.add_argument("--validation_protocol", required=True)\n'
                 '    return p.parse_args()')
    replace_once('    run_dir = Path(args.out_dir) / args.name\n'
                 '    run_dir.mkdir(parents=True, exist_ok=True)\n'
                 '    split = json.loads(Path(args.split).read_text())\n'
                 '    members = list(split["members"])\n'
                 '    if args.n_members:\n'
                 '        members = sorted(np.random.default_rng(args.seed).permutation(members)[:args.n_members].tolist())',
                 '    if args.resume or args.eval or args.n_members != 0:\n'
                 '        raise ValueError("Online D1 replay requires fresh training, all members and validation-only evaluation")\n'
                 '    split, validation_ids, required_epochs = load_validation_protocol(\n'
                 '        args.split, args.validation_protocol, args.epochs)\n'
                 '    policy = EarlyStopping()\n'
                 '    run_dir = Path(args.out_dir) / args.name\n'
                 '    run_dir.mkdir(parents=True, exist_ok=False)\n'
                 '    members = list(split["members"])\n'
                 '    validation_csv = run_dir / "validation_dice.csv"\n'
                 '    with validation_csv.open("x", newline="") as fh:\n'
                 '        csv.writer(fh).writerow(["epoch", "validation_mean_dice"])')
    replace_once('    save_at = sorted({int(e) for e in args.save_at.split(",") if e.strip()} | {args.epochs})',
                 '    save_at = required_epochs  # Frozen protocol: save every validation check.')
    replace_once('def main():', '''@torch.no_grad()
def validation_dice(net, ids, data_dir, stats, patch, device):
    """Same per-scan foreground macro Dice as the retrospective validator."""
    net.eval()
    values = []
    for image_id in ids:
        with np.load(Path(data_dir) / f"{image_id}.npz", allow_pickle=False) as z:
            ct, label = z["ct"], z["label"]
        logits = predict_logits(net, normalise(ct, stats), patch, device)
        d = dice_per_class(logits.argmax(0).numpy(), label, NUM_CLASSES)
        if not np.isfinite(d).any():
            raise ValueError("No finite validation Dice")
        values.append(float(np.nanmean(d)))
    return float(np.mean(values))


def main():''')
    replace_once('    print(f"Finished. Outputs in {run_dir}")', '''            # Evaluate only the frozen validation partition; never MIA test data.
            if done % policy.check_interval_epochs == 0:
                score = validation_dice(net, validation_ids, args.data_dir,
                                        stats, args.patch, device)
                stopped = policy.update(done, score)
                with validation_csv.open("a", newline="") as validation_fh:
                    csv.writer(validation_fh).writerow([done, score])
                print(f"Validation epoch {done}: Dice={score:.6f}; "
                      f"selected={policy.selected_epoch}; "
                      f"bad_checks={policy.bad_checks}/{policy.patience_checks}", flush=True)
                if stopped:
                    save(checkpoint(done), run_dir / "checkpoint_latest.pth")
                    print(f"EARLY STOP TRIGGERED at epoch {done}", flush=True)
                    break

    selection = policy.result(args.epochs)
    # Export the selected checkpoint, not the later trigger checkpoint.
    selected = run_dir / f"checkpoint_ep{policy.selected_epoch:04d}.pth"
    shutil.copyfile(selected, run_dir / "selected_checkpoint.pth")
    with (run_dir / "early_stopping_selection.json").open("x") as fh:
        json.dump(selection, fh, indent=2)
        fh.write("\\n")
    print(f"SELECTED CHECKPOINT: {policy.selected_epoch}")
    print(f"ACTUAL COMPLETED EPOCH: {policy.last_epoch}")
    print(f"Finished. Outputs in {run_dir}")''')
    compile(src, 'train_early_stopping.py', 'exec')
    return src


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    root = p.parse_args().root.resolve()
    base = root / 'code_torch21' / 'train.py'
    out = root / 'code_early_stopping_v2'
    if out.exists():
        raise FileExistsError('Output directory already exists; no overwrite')
    src = base.read_text()
    generated = build_source(src)
    out.mkdir(mode=0o700)
    target = out / 'train_early_stopping.py'
    target.write_text(generated)
    shutil.copyfile(Path(__file__).with_name('early_stopping.py'), out / 'early_stopping.py')
    info = {x.name: hashlib.sha256(x.read_bytes()).hexdigest()
            for x in (base, target, out / 'early_stopping.py')}
    (out / 'code_provenance.json').write_text(json.dumps(info, indent=2) + '\n')
    print('ONLINE TRAINER GENERATED: PASS')
    print('Original trainer unchanged:', info['train.py'])
    print('Output:', out)


if __name__ == '__main__':
    main()
