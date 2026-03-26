# Multilingual Comment Handling

## Problem

Survey comments may be in different languages, including Chinese. The pipeline needs to handle these correctly: cluster them together with English comments, produce English theme labels, and use a language-fair minimum length filter.

## Design

### Preprocessing — Token-based filtering

Replace character-based `MIN_COMMENT_LENGTH = 10` with token-based `MIN_TOKEN_COUNT = 3` using `tiktoken` with the `cl100k_base` encoding (matches `text-embedding-3-small`).

This gives a single universal threshold that works across languages: 3 tokens in Chinese is ~3 meaningful characters, 3 tokens in English is ~3 words.

Add `tiktoken` as a dependency.

### Embedding & Clustering — No changes

`text-embedding-3-small` is multilingual and maps semantically similar text close together regardless of language. UMAP and HDBSCAN operate on embedding vectors and are language-agnostic.

### Labeling — Prompt update

Update the system prompt to note that comments may be in various languages and to always produce English labels and descriptions.

### Output — No changes

Representative comments stay in their original language. No translation.

### Testing

- Update existing preprocess tests to use token-based filtering
- Add test with CJK text to verify short Chinese comments pass the filter while very short ones are filtered
- Add test with mixed-language comments

## Decisions

- **Tokenizer**: tiktoken with `cl100k_base` — aligns with how the embedding model processes text
- **Threshold**: 3 tokens minimum — filters trivially short comments in any language
- **Clustering**: Mixed — all languages cluster together by semantic similarity
- **Labels**: Always English, regardless of input language
- **Representative quotes**: Original language, no translation
