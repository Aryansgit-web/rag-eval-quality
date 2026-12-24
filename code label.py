import csv, os, textwrap
#"results/final/handcheck_claims.csv"
PATH = "C:\\Users\\ABC\\Downloads\\rag-eval (1)\\rag-eval\\results\\final\\handcheck_claims.csv"

with open(PATH, encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))


def save():
    with open(PATH, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


for i, r in enumerate(rows, 1):
    if r["human_label"].strip():
        continue
    os.system("cls" if os.name == "nt" else "clear")
    print("TEXT THE AI WAS GIVEN:\n")
    for line in r["context"].splitlines():
        print(textwrap.fill(line, 110))
    print("\n" + "=" * 110)
    print(f"{i} of {len(rows)}   QUESTION: {r['question']}")
    print(f"\nCLAIM: {r['claim']}\n")
    a = ""
    while a not in ("y", "n", "q"):
        a = input("Does the text above support this claim? y / n / q to quit: ").strip().lower()
    if a == "q":
        break
    r["human_label"] = a
    r["human_notes"] = input("Short reason (optional, press Enter to skip): ").strip()
    save()

print("Labelled:", sum(bool(r["human_label"].strip()) for r in rows), "of", len(rows))