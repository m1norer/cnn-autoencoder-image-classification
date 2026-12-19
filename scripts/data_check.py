from pathlib import Path

root = Path("data")
for split in ["seg_train", "seg_test"]:
    split_dir = root / split / split
    print(f"\n{split_dir}")
    for cls in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        n = len(list(cls.glob("*.jpg")))
        print(f"  {cls.name}: {n}")