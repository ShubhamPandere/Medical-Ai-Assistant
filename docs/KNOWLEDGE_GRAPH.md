# 📊 Knowledge Graph

The system uses a custom Medical Knowledge Graph to find diseases based on symptoms.

## 1. Where the data comes from
- **MedlinePlus**: We used the official topic summaries and links from the National Library of Medicine.
- **ICD-11**: We mapped everything to official ICD codes to make sure the terminology is correct.

## 2. How it was built
We wrote a script that goes through thousands of MedlinePlus topics and builds "connections" like:
- `Heartburn` -> is a symptom of -> `GERD`
- `Stomach ache` -> can be linked to -> `Gastritis`

The build script uses 10 parallel threads to talk to the WHO (World Health Organization) API and get the right codes for each disease.

## 3. How the "Graph-RAG" works
When the app sees a symptom in your transcript, it:
1.  Finds that symptom in the graph.
2.  Looks at all the diseases connected to it.
3.  Scores them based on how many symptoms they share.
4.  Generates a report using that specific evidence.

This makes the diagnosis very solid because it’s based on real medical relationships, not just "guessing" based on language.
