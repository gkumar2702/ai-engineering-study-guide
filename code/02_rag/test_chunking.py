from heading_chunking import HANDBOOK, QUERIES, BM25, fixed_size_chunks, heading_chunks

def test_fixed_chunks_cover_every_word_with_overlap():
    words = HANDBOOK.split()
    chunks = fixed_size_chunks(HANDBOOK, size=60, overlap=0.15)
    assert chunks[-1].split()[-1] == words[-1]
    first, second = chunks[0].split(), chunks[1].split()
    assert first[51:] == second[:9]  # step 51, so 9 words (15%) repeat

def test_heading_chunks_carry_their_heading_path():
    chunks = heading_chunks(HANDBOOK)
    assert [c.split(":")[0] for c in chunks] == [
        "Help centre > Plans and billing", "Help centre > Refunds",
        "Help centre > Account security", "Help centre > Data export"]
    assert not any("##" in c for c in chunks)

def test_long_section_is_split_with_overlap():
    para = " ".join(f"w{i}" for i in range(30))
    doc = f"## Long\n{para}\n\n{para.replace('w', 'x')}\n\n{para.replace('w', 'y')}\n"
    chunks = heading_chunks(doc, max_words=60, overlap=0.15)
    assert len(chunks) == 2
    first = chunks[0].removeprefix("Long: ").split()
    second = chunks[1].removeprefix("Long: ").split()
    assert len(first) == 60 and second[:9] == first[-9:]

def test_heading_aware_retrieves_more_answers():
    def hits(chunks):
        bm25 = BM25(chunks)
        n = 0
        for q, answer in QUERIES:
            s = bm25.scores(q)
            n += answer in chunks[max(range(len(chunks)), key=lambda i: s[i])]
        return n
    assert hits(heading_chunks(HANDBOOK)) == 6
    assert hits(fixed_size_chunks(HANDBOOK)) == 4
