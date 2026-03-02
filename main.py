"""
Homophone Sentence Builder — Dictionary-Sourced Edition
Uses CMU Pronouncing Dict + WordNet to find and stack homophones automatically.

Setup:
    pip install nltk
    python -c "import nltk; nltk.download('cmudict'); nltk.download('wordnet')"
"""

import nltk
from nltk.corpus import cmudict, wordnet as wn
from collections import defaultdict


def load_homophones():
    """
    Use CMU Pronouncing Dictionary to group words by pronunciation.
    Returns dict mapping pronunciation tuple -> list of spellings.
    """
    entries = cmudict.entries()
    pron_to_words = defaultdict(set)

    for word, pronunciation in entries:
        # Skip words with digits (alternate pronunciations like "live(2)")
        if any(c.isdigit() for c in word):
            continue
        pron_to_words[tuple(pronunciation)].add(word)

    return pron_to_words


def get_senses(word):
    """Get all distinct WordNet senses (synsets) for a word."""
    synsets = wn.synsets(word)
    senses = []
    seen_definitions = set()
    for ss in synsets:
        defn = ss.definition()
        if defn not in seen_definitions:
            seen_definitions.add(defn)
            senses.append({
                "synset": ss.name(),
                "pos": ss.pos(),
                "definition": defn,
            })
    return senses


def find_stackable_homophones(min_total_senses=4, min_spellings=1):
    """
    Find groups of homophones (including single-spelling polysemous words)
    that have many distinct meanings across all their spellings.
    """
    pron_to_words = load_homophones()
    results = []

    for pron, spellings in pron_to_words.items():
        # Collect all senses across all spellings
        all_senses = []
        spelling_senses = {}

        for word in sorted(spellings):
            senses = get_senses(word)
            if senses:
                spelling_senses[word] = senses
                all_senses.extend(
                    {"word": word, **s} for s in senses
                )

        if len(spellings) >= min_spellings and len(all_senses) >= min_total_senses:
            results.append({
                "pronunciations": pron,
                "spellings": sorted(spellings),
                "senses": all_senses,
                "total_senses": len(all_senses),
                "spelling_senses": spelling_senses,
            })

    # Sort by total number of distinct senses (most stackable first)
    results.sort(key=lambda x: x["total_senses"], reverse=True)
    return results


def build_stacked_phrase(entry, max_layers=None):
    """
    Build a stacked homophone phrase from a homophones entry.
    Picks one sense per layer, cycling through spellings.
    """
    senses = entry["senses"]
    if max_layers:
        senses = senses[:max_layers]

    words = [s["word"] for s in senses]
    stacked = " ".join(words)

    explanations = []
    for i, s in enumerate(senses, 1):
        pos_map = {"n": "noun", "v": "verb", "a": "adj", "r": "adv", "s": "adj"}
        pos = pos_map.get(s["pos"], s["pos"])
        explanations.append(
            f'  Layer {i}: "{s["word"]}" ({pos}) — {s["definition"]}'
        )

    return stacked, explanations


def display_top(n=20, max_layers=6):
    """Display the top N most stackable homophones."""
    print("Scanning CMU dict + WordNet for stackable homophones...")
    results = find_stackable_homophones(min_total_senses=4)

    print(f"\nFound {len(results)} candidate groups.")
    print(f"Showing top {n} by number of distinct senses:\n")
    print("=" * 70)

    for entry in results[:n]:
        spellings = ", ".join(entry["spellings"])
        total = entry["total_senses"]
        layers = min(total, max_layers)

        stacked, explanations = build_stacked_phrase(entry, max_layers=layers)

        print(f"\n{'─' * 70}")
        print(f"  Spellings: {spellings}")
        print(f"  Total distinct senses: {total} (showing {layers})")
        print(f'  Stacked phrase: "{stacked}"')
        print(f"  Breakdown:")
        for e in explanations:
            print(e)

    print(f"\n{'=' * 70}")


def interactive():
    """Search for a specific word and see its stackability."""
    word = input("\nEnter a word to explore: ").strip().lower()
    entries = cmudict.entries()

    # Find pronunciation(s) for this word
    prons = [p for w, p in entries if w == word]
    if not prons:
        print(f"'{word}' not found in CMU dict.")
        return

    pron = tuple(prons[0])

    # Find all homophones
    pron_to_words = load_homophones()
    spellings = pron_to_words.get(pron, {word})

    print(f"\nHomophones of '{word}': {', '.join(sorted(spellings))}")

    all_senses = []
    for sp in sorted(spellings):
        senses = get_senses(sp)
        for s in senses:
            all_senses.append({"word": sp, **s})
            print(f'  "{sp}" ({s["pos"]}) — {s["definition"]}')

    if all_senses:
        n = len(all_senses)
        stacked = " ".join(s["word"] for s in all_senses)
        print(f"\n  Max stack ({n} layers): \"{stacked}\"")


if __name__ == "__main__":
    display_top(n=15, max_layers=6)
    print("\n")
    interactive()