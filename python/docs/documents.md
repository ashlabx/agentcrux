# Searching your documents

Point it at a folder, and a model can answer from your files and say where it found the answer:

```python
from agentcrux import get_knowledge_provider, knowledge_tools

knowledge = get_knowledge_provider()  # a SQLite file, knowledge.db in the current folder
result = knowledge.add_folder("docs")
print(result.skipped)  # files that couldn't be read, and why

print(run_tools(llm, "How long do refunds take?", knowledge_tools(knowledge)).text)
```

| Kind | Files | Needs |
| --- | --- | --- |
| Text | plain text, code, Markdown, HTML, CSV, JSON and other text files | |
| Office | Word (`.docx`), PowerPoint (`.pptx`), OpenDocument (`.odt`, `.odp`, `.ods`) | |
| Other | e-books (`.epub`), emails (`.eml`), notebooks (`.ipynb`) | |
| PDF, Excel, RTF | `.pdf`, `.xlsx`, `.rtf` | `pip install "agentcrux[documents]"` |
| Scans and pictures | scanned PDF pages, `.png`, `.jpg`, `.webp`, `.gif` | a model that reads images |

- **Updating:** call `add_folder()` again. It takes in only files that changed, and drops those
  that are gone. `add_file()` adds one file, and `add_text()` a text from elsewhere.
- **Headings** become part of where a passage was found, such as "Results > Load test". In a Word
  file without real headings, short lines in bold are taken as headings. If you update from a version
  before 0.0.11, use a new knowledge file to get this for Word files that are already in it.
- **Scans and pictures:** pass `llm` to `get_knowledge_provider()`. Each one costs a call, but only
  once unless the file changes. A PDF page with any text isn't treated as a scan, so text inside
  its pictures is missed.
- **Not supported:** old Office files (`.doc`, `.xls`, `.ppt`), sound, video, zip files and files
  with a password. They are listed in `skipped`. To add a kind of file, pass `readers`, such as
  `{".log": read_log}`, with a function that turns bytes into a list of `Section`.
- **By word or by meaning,** as for memory. Set `embedding` in `KnowledgeLayerConfig` to
  [search by meaning](memory.md#searching-by-meaning). Every passage is then embedded when you add it. With
  a local model on a laptop without a graphics card, a few hundred passages can take minutes.
- **Left out of folders:** hidden files, links, `node_modules`, `venv`, and files that usually hold
  keys, such as `.pem`. Other secrets in your files aren't recognized, so choose the folder with
  care: the text is copied to a file that isn't encrypted, and what a search finds is sent to the
  model.
- **Trust:** if somebody else can write to the documents, they can try to give the model
  instructions. Be careful about combining this with tools that can do harm.
- **Size:** a search by meaning looks at every passage, which takes about a third of a second for
  10,000 of them.
- **Async:** `aadd_folder()`, `asearch()` and so on.

Example: [`ask_documents.py`](../examples/ask_documents.py).

[All pages](README.md)
