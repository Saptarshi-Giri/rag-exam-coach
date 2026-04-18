"""
knowledge_base.py
Builds the ChromaDB vector store from 12 curated exam-prep documents
covering GATE, UPSC, and GRE topics.
"""

import chromadb
from sentence_transformers import SentenceTransformer

DOCUMENTS = [
    {
        "id": "doc_001",
        "topic": "GATE Exam Overview",
        "text": (
            "GATE (Graduate Aptitude Test in Engineering) is a national-level entrance exam "
            "conducted jointly by IITs and IISc on behalf of MHRD. It tests understanding of "
            "undergraduate subjects in engineering, technology, and science. GATE scores are "
            "valid for 3 years and are used for admission to M.Tech/M.S. programs at IITs, NITs, "
            "and IIITs, as well as for PSU recruitment. The exam is 3 hours long, carries 100 marks, "
            "and consists of 65 questions — 10 from General Aptitude and 55 from the chosen subject. "
            "Negative marking applies: 1/3 mark deducted for 1-mark MCQs and 2/3 for 2-mark MCQs. "
            "Numerical Answer Type (NAT) questions carry no negative marks. GATE scores above 700 "
            "are generally considered competitive for top IITs."
        ),
    },
    {
        "id": "doc_002",
        "topic": "GATE Computer Science Syllabus",
        "text": (
            "The GATE CS syllabus covers: Engineering Mathematics (Linear Algebra, Calculus, "
            "Probability, Discrete Mathematics), Digital Logic, Computer Organization and Architecture, "
            "Programming and Data Structures (C language, arrays, stacks, queues, trees, graphs), "
            "Algorithms (sorting, searching, graph algorithms, time/space complexity), Theory of Computation "
            "(automata, grammars, Turing machines), Compiler Design (lexical analysis, parsing, code generation), "
            "Operating Systems (process management, memory management, file systems), Databases "
            "(ER model, relational algebra, SQL, normalization, transactions), Computer Networks "
            "(OSI model, TCP/IP, routing, congestion control). High-weightage topics: DS & Algorithms, "
            "DBMS, OS, and Computer Networks typically account for 60% of marks."
        ),
    },
    {
        "id": "doc_003",
        "topic": "GATE Study Strategy",
        "text": (
            "An effective GATE preparation strategy involves: (1) Understanding the syllabus and "
            "previous-year question (PYQ) patterns — solve at least 10 years of PYQs. (2) Subject-wise "
            "planning: allocate 4-5 months for core subjects and 2 months for revision. (3) Use standard "
            "textbooks: CLRS for Algorithms, Tanenbaum for OS & Networks, Ramakrishnan for DBMS. "
            "(4) Practice on platforms like GATE Overflow for community-solved PYQs. (5) Take at least "
            "10 full-length mock tests in the final 6 weeks. (6) Maintain a formula sheet and error log. "
            "Time management: skip questions you are unsure about in the first pass and return later. "
            "Never guess on MCQs due to negative marking. Always attempt NAT questions."
        ),
    },
    {
        "id": "doc_004",
        "topic": "UPSC Civil Services Exam Structure",
        "text": (
            "UPSC (Union Public Service Commission) conducts the Civil Services Examination (CSE) annually "
            "for recruitment to IAS, IPS, IFS, and other All India Services. The exam has three stages: "
            "(1) Preliminary Exam (Prelims) — two objective papers: GS Paper I (100 questions, 200 marks) "
            "and CSAT Paper II (80 questions, 200 marks). CSAT is qualifying with 33% cutoff. Negative "
            "marking of 1/3 per wrong answer. (2) Mains Exam — 9 descriptive papers: 2 language papers "
            "(qualifying), Essay, GS I-IV, and 2 Optional papers (total 1750 marks). (3) Personality Test "
            "(Interview) — 275 marks. Total marks: 2025. Final merit is based on Mains + Interview only."
        ),
    },
    {
        "id": "doc_005",
        "topic": "UPSC Prelims GS Paper I Topics",
        "text": (
            "UPSC Prelims GS Paper I covers: Current Events (national and international affairs of the "
            "past 1-2 years), History of India and the Indian National Movement, Indian and World "
            "Geography (physical, social, economic), Indian Polity and Governance (Constitution, "
            "political system, panchayati raj, public policy, rights issues), Economic and Social "
            "Development (sustainable development, poverty, inclusion, demographics, social sector "
            "initiatives), General issues on Environmental Ecology, Biodiversity and Climate Change, "
            "and General Science. High-priority areas: Polity (15-20 questions), History (12-15), "
            "Geography (10-12), Economy (10-12), and Current Affairs (15-20 questions). Reading "
            "The Hindu or Indian Express daily is essential for current affairs."
        ),
    },
    {
        "id": "doc_006",
        "topic": "UPSC Mains Strategy and Optional Subject",
        "text": (
            "UPSC Mains demands analytical writing, not mere factual recall. Tips: (1) Structure every "
            "answer with an introduction, body (3-4 dimensions: political, economic, social, environmental), "
            "and conclusion with a way forward. (2) Use diagrams, flowcharts, and maps where relevant. "
            "(3) For GS IV (Ethics), use case studies with multi-stakeholder analysis. (4) Optional "
            "subject selection: choose based on background knowledge, scoring potential, and overlap with "
            "GS syllabus. Popular high-scoring optionals: Sociology, Geography, Political Science, PSIR, "
            "Anthropology, History. (5) Essay paper is critical — practice 10 full essays before exam. "
            "Integrated preparation: NCERT books (6-12) form the base; supplement with standard references "
            "like Laxmikanth for Polity and Ramesh Singh for Economy."
        ),
    },
    {
        "id": "doc_007",
        "topic": "GRE Exam Overview",
        "text": (
            "The GRE (Graduate Record Examination) is administered by ETS and is required for graduate "
            "school admission in the USA, Canada, and other countries. The computer-based GRE General Test "
            "includes three sections: (1) Verbal Reasoning — 2 sections, 27 questions each, 41 minutes "
            "each. Tests reading comprehension, text completion, and sentence equivalence. Score: 130-170. "
            "(2) Quantitative Reasoning — 2 sections, 27 questions each, 47 minutes each. Tests arithmetic, "
            "algebra, geometry, and data analysis. Score: 130-170. (3) Analytical Writing — 1 section, "
            "2 essays (Analyze an Issue + Analyze an Argument), 30 minutes each. Score: 0-6 in 0.5 "
            "increments. Total test time: ~3 hours 45 minutes. No negative marking. Scores valid for 5 years."
        ),
    },
    {
        "id": "doc_008",
        "topic": "GRE Verbal Preparation",
        "text": (
            "GRE Verbal is vocabulary-intensive and logic-driven. Key strategies: (1) Vocabulary: Learn "
            "3500+ high-frequency GRE words using Magoosh flashcards or Manhattan Prep 500 Essential Words. "
            "Focus on roots, prefixes, and context clues. (2) Text Completion and Sentence Equivalence: "
            "Read the sentence for tone and logic before looking at answer choices. Eliminate distractors "
            "by checking if both words in SE produce similar-meaning sentences. (3) Reading Comprehension: "
            "Use active reading — annotate passage structure. For long passages, read first and last "
            "sentence of each paragraph. For Critical Reasoning questions, identify the conclusion and "
            "premises before answering. Target score of 160+ requires consistent RC accuracy. "
            "Practice resources: Official GRE materials by ETS, Manhattan 5lb Book, and Gregmat."
        ),
    },
    {
        "id": "doc_009",
        "topic": "GRE Quant Preparation",
        "text": (
            "GRE Quantitative covers four areas: (1) Arithmetic — fractions, decimals, percentages, "
            "ratio, number properties, prime factorization, LCM/GCD. (2) Algebra — equations, inequalities, "
            "functions, quadratics, coordinate geometry. (3) Geometry — lines, angles, triangles (Pythagorean "
            "theorem, special triangles), circles, polygons, 3D shapes. (4) Data Analysis — mean, median, "
            "mode, standard deviation, probability, permutations and combinations, Venn diagrams, "
            "bar/pie/line charts. Quantitative Comparison (QC) questions appear in every section — "
            "compare Quantity A and Quantity B; plug in values (0, 1, -1, fractions) to test edge cases. "
            "Data Interpretation: read graph axes and units carefully before calculating. Target 165+: "
            "solve official ETS guides twice and use Manhattan Prep for advanced QC strategies."
        ),
    },
    {
        "id": "doc_010",
        "topic": "GRE Analytical Writing",
        "text": (
            "GRE AWA tests critical thinking and persuasive writing. Two tasks: (1) Analyze an Issue — "
            "you take and defend a position on a given topic. Use 3 body paragraphs with specific examples "
            "from history, science, technology, or personal experience. Structure: hook introduction → "
            "your position → supporting argument 1 → supporting argument 2 → counterargument rebuttal → "
            "conclusion. (2) Analyze an Argument — you critique a given argument's logical flaws. DO NOT "
            "state your own opinion. Identify logical fallacies: correlation vs. causation, hasty "
            "generalisation, unrepresentative samples, false analogies, and unstated assumptions. "
            "Tips: aim for 450-550 words per essay. Use precise vocabulary but avoid overusing GRE words "
            "artificially. Score 5.0+ requires complex sentence structures, clear thesis, and no grammar errors. "
            "Practice: write 5 timed essays before the exam. Use ETS Scorecard for self-evaluation."
        ),
    },
    {
        "id": "doc_011",
        "topic": "Common Study Habits for All Competitive Exams",
        "text": (
            "Effective preparation habits that apply across GATE, UPSC, and GRE: (1) Spaced repetition: "
            "review material at increasing intervals (1 day, 3 days, 1 week, 1 month) using Anki flashcards. "
            "(2) Active recall: test yourself immediately after reading — close the book and write down "
            "what you remember. This is more effective than re-reading. (3) Pomodoro technique: study in "
            "25-minute focused blocks with 5-minute breaks. Take a 30-minute break after 4 Pomodoros. "
            "(4) Error log: maintain a notebook for every question you get wrong — revisit weekly. "
            "(5) Mock tests: simulate real exam conditions — timed, no interruptions, full paper. "
            "Analyse every mock test: time spent per question, accuracy per topic, improvement areas. "
            "(6) Sleep 7-8 hours — memory consolidation happens during sleep. Study new material in the "
            "morning and review older material at night."
        ),
    },
    {
        "id": "doc_012",
        "topic": "Exam Day Tips and Stress Management",
        "text": (
            "Exam day performance tips: (1) Night before: do not study new material. Light revision only. "
            "Prepare your ID proof, hall ticket, stationery, and water bottle the evening before. "
            "(2) Morning: eat a light meal, avoid caffeine if you are not used to it, reach the centre "
            "30 minutes early. (3) During the exam: read every question fully before answering. For MCQs, "
            "eliminate obviously wrong options first. In GATE, flag uncertain questions and return to them. "
            "In GRE, there is no skipping — make your best guess. (4) Time management: allocate time per "
            "section and stick to it. Do not spend more than 2 minutes on any single 1-mark question. "
            "(5) Stress management: practice 4-7-8 breathing (inhale 4s, hold 7s, exhale 8s) if anxious. "
            "Visualise a successful exam attempt before sleeping. Remember: one exam does not define you — "
            "multiple attempts are allowed for GATE and GRE."
        ),
    },
]


def build_knowledge_base():
    """Build and return a ChromaDB collection loaded with all exam-prep documents."""
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    client = chromadb.Client()

    collection = client.get_or_create_collection("exam_coach_kb")

    texts = [doc["text"] for doc in DOCUMENTS]
    embeddings = embedder.encode(texts).tolist()
    ids = [doc["id"] for doc in DOCUMENTS]
    metadatas = [{"topic": doc["topic"]} for doc in DOCUMENTS]

    collection.add(
        documents=texts,
        embeddings=embeddings,
        ids=ids,
        metadatas=metadatas,
    )

    print(f"[KB] Loaded {len(DOCUMENTS)} documents into ChromaDB.")
    return collection, embedder


# Quick retrieval test when run directly
if __name__ == "__main__":
    col, emb = build_knowledge_base()
    test_queries = [
        "How should I prepare for GATE?",
        "What topics are in GRE verbal?",
        "UPSC prelims negative marking",
    ]
    for q in test_queries:
        vec = emb.encode([q]).tolist()
        results = col.query(query_embeddings=vec, n_results=2)
        topics = [m["topic"] for m in results["metadatas"][0]]
        print(f"Q: {q}\n  -> {topics}\n")