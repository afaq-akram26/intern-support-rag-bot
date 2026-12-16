# Intern Support AI Bot (RAG)

## Objective
Answer intern questions from internship documents, with source references.

## How it works
Documents (split by section) -> Sentence Transformers embeddings -> ChromaDB -> top 3 passages -> Gemini -> answer in Streamlit.

## Setup
1. Activate your virtual environment.
2. `pip install -r requirements.txt`
3. Copy `.env.example` to `.env` and add your key from Google AI Studio.
4. `streamlit run app.py`

## Test questions
| Question | Expected |
|---|---|
| What is the submission deadline? | 19 December, with source |
| When are certificates announced? (then: "Where do I submit?") | 20 December, then the portal |
| How do I ask for an extension? | Sample FAQ answer |
| Who won the cricket world cup? | Polite "not found" |
| Remove the key from .env, restart, ask a question | Clear error message |

## Data
`official_brief.md` summarises the project brief. `sample_faq.md` is invented sample data.

## Screenshots
![Chat](screenshots/chat.png)

![Sources](screenshots/sources.png)

![Error handling](screenshots/error.png)

## Challenges faced
- **Model download failed:** The embedding model download stopped with a "502 Bad Gateway" error. Running the download command again solved it.
- **Gemini request error:** The app showed "client has been closed". I fixed it in `rag.py` by storing the Gemini client in a variable.
- **Missing sources:** Sources disappeared when I asked several questions together, including an unrelated one. I changed the condition so they are hidden only when the whole answer is "not found".
