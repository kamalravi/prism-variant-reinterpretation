from . import run_collection

if __name__ == "__main__":
    candidates = run_collection()
    print(f"\n✅ Ready for triage: {len(candidates)} candidate posts")
    if candidates:
        sample = candidates[0]
        print(f"\nSample post:")
        print(f"  Subreddit : r/{sample['subreddit']}")
        print(f"  Title     : {sample['title'][:80]}")
        print(f"  URL       : {sample['url']}")
