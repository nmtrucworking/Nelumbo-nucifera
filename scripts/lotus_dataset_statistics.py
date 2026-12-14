"""Read the single frozen standard and print its current split statistics."""
from collections import Counter
from scripts.lotus_complete_dataset import load_standard_dataset

def main():
    data, fingerprint, _ = load_standard_dataset()
    print('Frozen standard:',fingerprint)
    for split, rows in data['splits'].items():
        print(split, 'images:',len(rows), 'groups:',dict(Counter(r['kind'] for r in rows)),
              'bbox:',sum(len(r['boxes']) for r in rows))

if __name__=='__main__':main()
