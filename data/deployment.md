# How this application is deployed

The source code lives in a public GitHub repository. Every push to the main branch triggers a GitHub Actions workflow that automates the whole deployment.

## Continuous integration

The first job installs the lightweight test dependencies and runs the unit tests with pytest. The tests use a fake embedding function, so they run in seconds without downloading any model. If a test fails the deployment is stopped.

## Building the index in the pipeline

The second job installs sentence-transformers and runs the Python script build_index.py. It loads the documents, splits them into chunks, embeds every chunk with all-MiniLM-L6-v2 and writes the vectors to index.json. Indexing happens at build time, so the knowledge base is always in sync with the repository.

## Continuous deployment to Hugging Face Spaces

The same job uploads the web folder and the generated index to a static Hugging Face Space using the huggingface_hub library. Hugging Face Spaces is a free public cloud platform for machine learning demos. The workflow authenticates with an access token stored as the GitHub secret HF_TOKEN, so no credentials are written in the code.

## Running the models in the browser

The static page uses transformers.js to run the same all-MiniLM-L6-v2 embedding model in the browser, so question vectors are compatible with the vectors built in Python. Answers are generated in the browser by LaMini-Flan-T5-248M, a small instruction-tuned model. No server and no paid API key are needed.
