# MOVIE RECOMMENDATION SYSTEM
## Comprehensive Project Documentation

---

## EXECUTIVE SUMMARY

This project is an **end-to-end Movie Recommendation System** that combines machine learning with modern web technologies to provide personalized movie suggestions. The system uses TF-IDF (Term Frequency-Inverse Document Frequency) vectorization for content-based recommendations alongside genre-based filtering and integrates real-time movie data from The Movie Database (TMDB) API.

### Key Features:
- Hybrid recommendation engine (TF-IDF + Genre-based)
- Modern web interface with Streamlit
- FastAPI backend with CORS support
- Real-time TMDB integration
- Scalable pickle-based data persistence
- Movie search with autocomplete suggestions

---

## TECHNOLOGY STACK

### Backend
- **Framework**: FastAPI 0.111.0 - Modern async Python web framework
- **Async HTTP Client**: httpx 0.27.0 - For non-blocking TMDB API calls
- **Environment Management**: python-dotenv 1.0.1 - Secure API key handling

### Data Science & ML
- **Data Processing**: pandas 2.2.2, numpy 2.0.1
- **Machine Learning**: scikit-learn 1.5.1 - TF-IDF vectorization
- **Sparse Matrix Operations**: scipy 1.13.1 - Efficient matrix computations
- **Model Serialization**: pickle - Pre-computed models stored as .pkl files

### Frontend
- **UI Framework**: Streamlit 1.36.0 - Rapid Python web app development
- **HTTP Requests**: requests - Simple sync API calls from frontend

### Infrastructure
- **Language**: Python 3.11.9
- **Server**: Uvicorn 0.30.1 - ASGI server for FastAPI
- **Deployment**: Render compatible (runtime.txt support)

### External APIs
- **TMDB API**: Movie database with poster images, metadata, trending content
- **Image CDN**: image.tmdb.org/t/p/w500 - Movie poster delivery

---

## PROJECT STRUCTURE & FILE BREAKDOWN

### 1. MAIN.PY - FastAPI Backend (14 KB)

**Purpose**: Core backend API server that handles all business logic

#### Key Components:

**Environment Setup (Lines 1-25)**
```
- Loads TMDB_API_KEY from .env file
- Sets TMDB_BASE = "https://api.themoviedb.org/3"
- Validates API key at startup (fails fast on missing credentials)
```

**FastAPI Application (Lines 28-34)**
```
- Initializes FastAPI app with title and version
- Adds CORS middleware with allow_origins=["*"]
- Enables cross-origin requests for local Streamlit frontend
```

**Data Models - Pydantic (Lines 54-80)**
```
Four main data models for type safety:

1. TMDBMovieCard
   - tmdb_id (int): Unique TMDB identifier
   - title (str): Movie name
   - poster_url (Optional[str]): Image URL
   - release_date (Optional[str]): Release date
   - vote_average (Optional[float]): TMDB rating

2. TMDBMovieDetails
   - Extends TMDBMovieCard
   - Adds: overview, poster_url, backdrop_url, genres

3. TFIDFRecItem
   - title (str): Recommended movie title
   - score (float): Cosine similarity score (0-1)
   - tmdb (Optional[TMDBMovieCard]): Poster + metadata

4. SearchBundleResponse
   - Combines movie details + TF-IDF recs + genre recs
   - Single endpoint response for complete movie view
```

**Pickle Data Loading (Lines 37-50)**
```
Four .pkl files loaded at startup:

1. df.pkl (29 MB)
   - Main dataset: DataFrame with movie titles and metadata
   - Pre-computed from movies.ipynb notebook
   - Contains all movies for TF-IDF matching

2. indices.pkl (1.4 MB)
   - Mapping: title -> index position in tfidf_matrix
   - Type: dict or pandas Series
   - Used to find which row in matrix corresponds to query movie

3. tfidf_matrix.pkl (19 MB)
   - Sparse matrix: (n_movies, n_features)
   - Contains TF-IDF vectors for each movie
   - Uses scipy.sparse format for memory efficiency
   - Enables cosine similarity computation

4. tfidf.pkl (2 MB)
   - Trained TfidfVectorizer object
   - Optional: not directly used in recommendations
   - Can be used for new data transformation
```

**Utility Functions (Lines 84-166)**

```
_norm_title(t: str) -> str
├─ Converts title to lowercase, stripped
└─ Used for consistent title lookups

make_img_url(path: str) -> str
├─ Converts TMDB poster_path to full CDN URL
└─ Returns: "https://image.tmdb.org/t/p/w500{path}"

tmdb_get(path: str, params: dict) -> dict
├─ Async TMDB API call with error handling
├─ Injects api_key into query params
├─ Network errors → 502 HTTPException
└─ TMDB errors → 502 with detail message

tmdb_cards_from_results(results: list) -> List[TMDBMovieCard]
├─ Converts raw TMDB results to card objects
├─ Extracts: id, title, poster_path, release_date, vote_average
└─ Handles missing fields gracefully

tmdb_movie_details(movie_id: int) -> TMDBMovieDetails
├─ Fetches single movie from TMDB /movie/{id}
├─ Returns: full details object with genres, backdrop
└─ Used by details page

tmdb_search_movies(query: str) -> dict
├─ Raw TMDB search results
├─ Returns "results" array for parsing
└─ Used by autocomplete frontend

tmdb_search_first(query: str) -> dict
└─ Returns best match from TMDB search
```

**TF-IDF Recommendation Engine (Lines 169-250)**

```
build_title_to_idx_map(indices: Any) -> Dict
├─ Converts indices.pkl (dict or Series) to normalized map
├─ Handles both dict and pandas Series formats
└─ Result: {normalized_title: row_index_in_matrix}

get_local_idx_by_title(title: str) -> int
├─ Looks up movie in TITLE_TO_IDX map
├─ Raises 404 if not in local dataset
└─ Returns row index for matrix operations

tfidf_recommend_titles(query_title: str, top_n: int) -> List[Tuple[str, float]]
├─ Core recommendation algorithm:
│  1. Get query movie's TF-IDF vector (row in matrix)
│  2. Compute cosine similarity: matrix @ query_vector
│  3. Sort by score descending
│  4. Return top N (excluding query movie itself)
├─ Returns: [(title, score), ...]
├─ Score range: 0 (dissimilar) to 1 (identical)
└─ Silent failure: returns [] if title not in local data

attach_tmdb_card_by_title(title: str) -> Optional[TMDBMovieCard]
├─ For each local recommendation, fetch poster from TMDB
├─ Searches TMDB by title to get poster_url, release_date, rating
├─ Returns card with TMDB metadata
└─ Returns None if TMDB search fails (doesn't crash endpoint)
```

**API Routes (Lines 278-350)**

```
GET /health
└─ Simple health check: {"status": "ok"}

GET /home
├─ Query params: category (trending|popular|top_rated|etc), limit
├─ Response: List[TMDBMovieCard]
├─ Used by: Home feed in Streamlit
└─ Logic: Calls TMDB /trending or /movie/{category}

GET /tmdb/search
├─ Query params: query (search term), page
├─ Response: Raw TMDB shape with "results" array
├─ Used by: Search suggestions + grid display
└─ Streamlit parses results for autocomplete

GET /movie/id/{tmdb_id}
├─ Path param: TMDB movie ID
├─ Response: TMDBMovieDetails (full details)
├─ Used by: Details page
└─ Gets poster, genres, overview, backdrop

GET /recommend/genre
├─ Query params: tmdb_id, limit
├─ Logic: Get first genre from movie → discover similar
├─ Response: List[TMDBMovieCard] (excluding input movie)
├─ Used by: Fallback recommendations if TF-IDF fails
└─ TMDB endpoint: /discover/movie with genre filter

GET /recommend/tfidf (Debug route)
├─ Query params: title, top_n
├─ Returns raw TF-IDF recommendations with scores
├─ Used by: Testing/debugging recommendation quality
└─ Response: [{"title": str, "score": float}, ...]

GET /movie/search (Bundle endpoint - CRITICAL)
├─ Query params: query, tfidf_top_n, genre_limit
├─ Response: SearchBundleResponse
├─ Logic:
│  1. Search TMDB for best match → get movie details
│  2. Get TF-IDF recommendations → attach TMDB cards
│  3. Get genre recommendations
│  4. Bundle all into single response
├─ Used by: Details page to show recs
├─ Error handling: TF-IDF failures don't crash endpoint
└─ Returns genre recommendations as fallback
```

**Startup Hook (Lines 253-270)**

```
@app.on_event("startup")
├─ Loads all 4 pickle files into memory
├─ Builds TITLE_TO_IDX normalized map
├─ Validates df has 'title' column
├─ Fails early if files missing (500 error on first request)
└─ One-time load: runs once when server starts
```

---

### 2. APP.PY - Streamlit Frontend (12 KB)

**Purpose**: User-facing web interface for searching, viewing, and getting recommendations

#### Key Components:

**Configuration (Lines 1-40)**

```
API_BASE = https://smart-movie-recommender-9usy.onrender.com/
├─ Production: Render deployment URL
└─ Local dev: http://localhost:8501(FastAPI server)

TMDB_IMG = "https://image.tmdb.org/t/p/w500"
└─ CDN URL for poster images

st.set_page_config(...)
├─ page_title="Movie Recommender"
├─ page_icon="🎬"
└─ layout="wide" (full width columns)

CSS Styles (Lines 8-19)
├─ .block-container: max-width 1400px, padding
├─ .small-muted: Secondary text (gray, 0.92rem)
├─ .movie-title: Truncate long titles (height: 2.3rem overflow)
└─ .card: Rounded borders, light background (modern look)
```

**State Management (Lines 42-75)**

```
Session State Pattern:
├─ st.session_state.view: "home" or "details"
│  └─ Controls which page is displayed
├─ st.session_state.selected_tmdb_id: int or None
│  └─ Currently viewed movie ID

Query Parameters Integration:
├─ ?view=home → st.session_state.view = "home"
├─ ?view=details&id=550 → Show movie ID 550
└─ Enables shareable URLs + browser back button

Navigation Functions:
├─ goto_home()
│  ├─ Set view="home"
│  ├─ Update query_params
│  └─ st.rerun() to refresh page

└─ goto_details(tmdb_id)
   ├─ Set view="details" + selected_tmdb_id
   ├─ Update query_params["id"] = tmdb_id
   └─ st.rerun() to refresh
```

**API Helper Functions (Lines 81-168)**

```
@st.cache_data(ttl=30)
api_get_json(path: str, params: dict) -> (dict, str)
├─ Cached API calls (30 second TTL for autocomplete)
├─ Makes GET request to API_BASE{path}
├─ Returns (data, error_message)
├─ Timeout: 25 seconds
└─ Never crashes: returns (None, error_str) on failure

poster_grid(cards, cols, key_prefix)
├─ Display grid of movie posters
├─ Layout: Calculate rows from len(cards) + cols
├─ Each poster:
│  ├─ st.image(poster_url)
│  ├─ "Open" button → goto_details(tmdb_id)
│  └─ Movie title below (truncated)
└─ key_prefix: Unique button IDs to prevent collisions

to_cards_from_tfidf_items(tfidf_items) -> List[dict]
├─ Convert TFIDFRecItem to card format
├─ Extract: tmdb_id, title, poster_url
├─ Filters: Only items with tmdb data
└─ Used for displaying TF-IDF recommendations

parse_tmdb_search_to_cards(data, keyword, limit)
├─ Robust parsing for TMDB search results
├─ Handles two API response shapes:
│  1. {"results": [{id, title, poster_path, ...}]}
│  2. [{tmdb_id, title, poster_url, ...}]
├─ Word-matching filter: title contains keyword
├─ Returns: (suggestions list, cards list)
├─ suggestions: [(label, tmdb_id), ...]
│  └─ label format: "Title (2020)"
└─ cards: Top 24 for grid display
```

**Sidebar (Lines 218-240)**

```
Left sidebar menu:
├─ 🏠 Home button → goto_home()
├─ Category dropdown: trending|popular|top_rated|upcoming|now_playing
│  └─ Default: trending
└─ Grid columns slider: 4-8 columns (default 6)
```

**Header (Lines 242-251)**

```
Title: "🎬 Movie Recommender"
Subtitle: "Type keyword → suggestions → open → details + recommendations"
Divider
```

**HOME VIEW (Lines 263-305)**

```
When st.session_state.view == "home":

1. Search Input
   └─ text_input("Search by movie title (keyword)")
      └─ User types: "avenger", "batman", "love"

2. If typed (>= 2 chars):
   ├─ Call api_get_json("/tmdb/search", params={"query": typed})
   ├─ Parse results: parse_tmdb_search_to_cards()
   ├─ Display dropdown:
   │  ├─ "-- Select a movie --"
   │  └─ Top 10 suggestions with years
   ├─ On selection:
   │  └─ goto_details(selected_tmdb_id)
   └─ Display grid:
      └─ poster_grid(cards, cols=grid_cols)

3. If NOT typed:
   ├─ Show home feed
   ├─ Call api_get_json("/home", params={"category": home_category})
   ├─ Display: f"🏠 Home – {category.title()}"
   └─ poster_grid(home_cards)
```

**DETAILS VIEW (Lines 309-365)**

```
When st.session_state.view == "details" and selected_tmdb_id set:

1. Validation
   ├─ Check: tmdb_id exists
   └─ If not: show "No movie selected" + back button

2. Top bar
   ├─ Left col: "🔄 Movie Details"
   └─ Right col: "← Back to Home" button

3. API call: api_get_json(f"/movie/id/{tmdb_id}")
   └─ Gets TMDBMovieDetails

4. Two-column layout:
   
   LEFT COLUMN (Poster):
   ├─ Card div
   ├─ st.image(poster_url)
   └─ Stylized with border/shadow
   
   RIGHT COLUMN (Details):
   ├─ Card div
   ├─ Movie title (H2)
   ├─ Release: {date}
   ├─ Genres: {comma-separated list}
   ├─ Overview (long text)
   └─ All wrapped in styled card div

5. Backdrop image (if available)
   └─ st.image(backdrop_url, use_column_width=True)

6. Recommendations Section:
   ├─ H3: "✅ Recommendations"
   ├─ Call bundle endpoint:
   │  └─ api_get_json("/movie/search",
   │     params={
   │        "query": movie_title,
   │        "tfidf_top_n": 12,
   │        "genre_limit": 12
   │     })
   ├─ Response: SearchBundleResponse
   │
   ├─ Display two grids:
   │  1. "📍 Similar Movies (TF-IDF)"
   │     └─ poster_grid(tfidf_recommendations)
   │  2. "🎭 More Like This (Genre)"
   │     └─ poster_grid(genre_recommendations)
   │
   └─ Fallback logic:
      └─ If bundle fails: Try /recommend/genre only
```

---

### 3. MOVIES.IPYNB - Data Preparation Notebook (125 KB)

**Purpose**: Data processing pipeline that creates the pickle files

#### Workflow (Inferred from output files):
```
1. Load raw movie data (title, overview, genres, etc.)

2. Data cleaning
   ├─ Remove duplicates
   ├─ Normalize titles
   └─ Handle missing values

3. Feature engineering
   ├─ Combine text: title + overview + genres
   └─ Create vocabulary for vectorization

4. TF-IDF Vectorization
   ├─ Use: sklearn.feature_extraction.text.TfidfVectorizer
   ├─ Input: Combined text per movie
   ├─ Output: Sparse matrix (n_movies x n_features)
   └─ Save: tfidf_matrix.pkl

5. Create indices mapping
   ├─ title → row_index in tfidf_matrix
   ├─ Format: dict or pandas Series
   └─ Save: indices.pkl

6. Save artifacts
   ├─ df.pkl: Full DataFrame with titles
   ├─ tfidf.pkl: Fitted TfidfVectorizer object
   ├─ tfidf_matrix.pkl: Sparse TF-IDF matrix
   └─ indices.pkl: Title to index mapping
```

---

### 4. REQUIREMENTS.TXT - Dependencies (512 B)

```
Web Framework
├─ fastapi==0.111.0 (Backend)
├─ uvicorn==0.30.1 (ASGI server)
└─ streamlit==1.36.0 (Frontend)

HTTP Clients
├─ httpx==0.27.0 (Async, used in backend)
└─ requests (Implicit, used in frontend)

Data Science Stack
├─ pandas==2.2.2 (Data manipulation)
├─ numpy==2.0.1 (Numerical operations)
├─ scipy==1.13.1 (Sparse matrices, linear algebra)
├─ scikit-learn==1.5.1 (ML: TF-IDF vectorizer)
└─ python-dotenv==1.0.1 (Environment variables)
```

---

### 5. RUNTIME.TXT - Python Version (512 B)

```
python-3.11.9
├─ Used by: Heroku / Render for deployment
└─ Ensures consistent Python version across environments
```

---

### 6. CONFIG FILES

**.env (Not uploaded, required for production)**
```
TMDB_API_KEY=your_tmdb_api_key_here
├─ Obtained from: https://www.themoviedb.org/settings/api
├─ Injected at runtime by load_dotenv()
└─ Never committed to git (in .gitignore)

.gitignore file:
├─ *.pkl files (too large for git)
├─ *.csv files (data files)
├─ .env (secret keys)
├─ __pycache__ (Python cache)
└─ venv/ (virtual environment)
```

---

## SYSTEM ARCHITECTURE

```
                    ┌─────────────────────────┐
                    │   STREAMLIT FRONTEND    │
                    │      (app.py)           │
                    │  - Search interface     │
                    │  - Movie grid display   │
                    │  - Details page         │
                    └────────────┬────────────┘
                                 │
                    ┌────────────▼────────────┐
                    │   HTTP Requests         │
                    │   (API_BASE URL)        │
                    └────────────┬────────────┘
                                 │
    ┌────────────────────────────┼────────────────────────────┐
    │                            │                            │
    ▼                            ▼                            ▼
┌──────────────┐        ┌──────────────┐        ┌──────────────┐
│  /tmdb/search│        │/movie/id/{id}│        │/movie/search │
│   (Search)   │        │  (Details)   │        │  (Bundle)    │
└──────────────┘        └──────────────┘        └──────────────┘
    │                            │                            │
    └────────────────────────────┼────────────────────────────┘
                                 │
                    ┌────────────▼────────────┐
                    │   FASTAPI BACKEND       │
                    │     (main.py)           │
                    │                         │
                    │  ┌─────────────────┐    │
                    │  │ TMDB API Client │    │
                    │  │  (httpx)        │    │
                    │  └────────┬────────┘    │
                    │           │             │
                    │  ┌────────▼────────┐    │
                    │  │ TF-IDF Engine   │    │
                    │  │ (Recommendation)│    │
                    │  └────────┬────────┘    │
                    │           │             │
                    │  ┌────────▼────────┐    │
                    │  │ Genre Filter    │    │
                    │  │ (Fallback)      │    │
                    │  └─────────────────┘    │
                    │                         │
                    └────────┬────────────────┘
                             │
        ┌────────────────────┼────────────────────┐
        │                    │                    │
        ▼                    ▼                    ▼
    ┌──────────┐        ┌──────────────┐    ┌──────────┐
    │  df.pkl  │        │tfidf_matrix.│    │indices.  │
    │ (29 MB)  │        │pkl (19 MB)   │    │pkl(1.4MB)│
    │ Movie    │        │ Sparse TF-IDF│    │Title→Index
    │DataFrame │        │ Vectors      │    │Mapping
    └──────────┘        └──────────────┘    └──────────┘
        │                    │                    │
        └────────────────────┼────────────────────┘
                             │
                    ┌────────▼────────┐
                    │   PICKLE LAYER  │
                    │  (Startup Load) │
                    └─────────────────┘
                             │
        ┌────────────────────┼────────────────────┐
        │                    │                    │
        ▼                    ▼                    ▼
    ┌──────────┐       ┌──────────────┐    ┌──────────┐
    │  TMDB    │       │Local ML Model│    │ Cached   │
    │Database  │       │(TF-IDF)      │    │ Results  │
    │(External)│       │              │    │          │
    └──────────┘       └──────────────┘    └──────────┘
```

---

## DATA FLOW - STEP BY STEP

### Scenario 1: User Searches for a Movie

```
1. User types "batman" in search box (HOME view)
   │
2. Streamlit detects input (>=2 chars)
   │
3. Call: POST /tmdb/search?query=batman
   │
4. FastAPI tmdb_get() makes async httpx call to TMDB API
   │
5. TMDB returns: {"results": [{id: 89, title: "Batman", poster_path: "/..."}, ...]}
   │
6. Frontend parse_tmdb_search_to_cards() converts results
   ├─ Filters by keyword match (contains "batman")
   ├─ Top 10 as suggestions: [(label, id), ...]
   └─ Top 24 as grid cards
   │
7. Display dropdown + grid
   │
8. User clicks "Open" on grid card
   │
9. goto_details(89) → view="details", selected_tmdb_id=89
```

### Scenario 2: User Views Movie Details & Recommendations

```
1. goto_details(89) sets selected_tmdb_id and reruns
   │
2. HOME view → DETAILS view
   │
3. Display top bar + back button
   │
4. Call: GET /movie/id/89
   ├─ FastAPI calls tmdb_get("/movie/89", ...)
   ├─ Returns: TMDBMovieDetails
   │  ├─ title: "Batman Begins"
   │  ├─ overview: "When his parents are killed..."
   │  ├─ genres: [{id: 28, name: "Action"}, ...]
   │  ├─ poster_url: "https://image.tmdb.org/t/p/w500/..."
   │  └─ backdrop_url: "..."
   │
5. Display poster (left), details (right), backdrop
   │
6. Call: GET /movie/search?query=Batman Begins&tfidf_top_n=12&genre_limit=12
   │
7. Backend logic:
   ├─ Search TMDB for "Batman Begins" → get best match + details
   ├─ Get TF-IDF recommendations:
   │  ├─ Get local index: TITLE_TO_IDX["batman begins"] = 45
   │  ├─ Get query vector: tfidf_matrix[45]
   │  ├─ Compute scores: tfidf_matrix @ vector.T
   │  ├─ Sort descending, take top 12
   │  └─ For each recommendation, call TMDB search to get poster
   │
   ├─ Get genre recommendations:
   │  ├─ Extract first genre: "Action" (id: 28)
   │  └─ Call TMDB /discover/movie?with_genres=28
   │     └─ Get 12 popular action movies
   │
   └─ Return SearchBundleResponse (details + tfidf_items + genre_recs)
   │
8. Display:
   ├─ Section: "📍 Similar Movies (TF-IDF)"
   │  └─ poster_grid(tfidf_recommendations, cols=6)
   │
   └─ Section: "🎭 More Like This (Genre)"
      └─ poster_grid(genre_recommendations, cols=6)
```

### Scenario 3: Home Feed (Category Browse)

```
1. User doesn't type anything in search box
   │
2. Display home feed based on sidebar category selection
   │
3. Call: GET /home?category=trending&limit=24
   │
4. Backend logic:
   ├─ If category == "trending":
   │  └─ Call TMDB /trending/movie/day → get 24 trending movies
   │
   ├─ Else (popular, top_rated, etc):
   │  └─ Call TMDB /movie/{category} → get movies in that category
   │
   └─ Convert to TMDBMovieCard list
   │
5. Frontend displays: "🏠 Home – Trending"
   │
6. Display poster_grid(24 cards, cols=grid_cols)
   │
7. User clicks on any poster → goto_details(tmdb_id)
```

---

## KEY ALGORITHMS & FORMULAS

### 1. TF-IDF (Term Frequency-Inverse Document Frequency)

Used for finding similar movies based on text content.

```
Formula:
  TF-IDF(term, document) = TF(term, doc) × IDF(term)

Where:
  TF = frequency of term in document / total terms in document
  IDF = log(total documents / documents containing term)

Process:
  1. Each movie: combined text = title + overview + genres
  2. Vectorizer creates vocabulary from all movies
  3. Sparse matrix created: (n_movies × n_vocabulary)
  4. Matrix[i][j] = TF-IDF score of term j in movie i

Example:
  Movie 1: "The Dark Knight" (action thriller batman)
  Movie 2: "Batman Begins" (action thriller batman)
  Movie 3: "Inception" (sci-fi thriller dream)
  
  TF-IDF vectors computed for each
  │
  ├─ "action": high in 1,2; low in 3
  ├─ "thriller": high in 1,2,3
  ├─ "batman": high in 1,2; zero in 3
  └─ "dream": zero in 1,2; high in 3
```

### 2. Cosine Similarity (Recommendation Metric)

Used to find movies most similar to the query movie.

```
Formula:
  similarity(A, B) = (A · B) / (||A|| × ||B||)
  
  Where:
  - A · B = dot product of vectors
  - ||A|| = magnitude of vector A
  - Range: 0 (completely different) to 1 (identical)

Implementation in code:
  scores = tfidf_matrix @ query_vector.T
  │
  └─ Matrix multiplication gives cosine similarity
     (optimized by scipy sparse matrices)

Example:
  Query: Movie "Batman Begins"
  ├─ Vector from tfidf_matrix[45]
  ├─ Compute: scores = matrix @ vector.T
  │
  └─ Results:
     Movie 34: "The Dark Knight" → similarity = 0.89 ✅ (highly similar)
     Movie 156: "Spider-Man" → similarity = 0.42 ⚠️ (moderately similar)
     Movie 200: "Inception" → similarity = 0.15 ❌ (low similarity)
```

### 3. Genre-Based Fallback

Simple but effective for when TF-IDF fails.

```
Process:
  1. Get movie details from TMDB
  2. Extract first genre (e.g., "Action")
  3. Use TMDB /discover/movie endpoint:
     ├─ Filter: with_genres=28 (Action ID)
     ├─ Sort: popularity.desc
     ├─ Return: Top N movies of that genre
     └─ Exclude: the input movie itself
```

---

## DEPLOYMENT ARCHITECTURE

### Development (Local)

```
Terminal 1: Run FastAPI
$ pip install -r requirements.txt
$ uvicorn main:app --reload
  → Server at http://127.0.0.1:8000

Terminal 2: Run Streamlit
$ streamlit run app.py
  → Frontend at http://localhost:8501
  → API_BASE = "http://127.0.0.1:8000"
```

### Production (Heroku/Render)

```
Setup:
├─ Push code to GitHub
├─ Render reads runtime.txt → uses Python 3.11.9
├─ Render installs: pip install -r requirements.txt
├─ Render starts:
│  ├─ FastAPI backend: uvicorn main:app --host 0.0.0.0 --port 8000
│  └─ Streamlit frontend: streamlit run app.py --server.port=8501
│
└─ Environment variables:
   ├─ TMDB_API_KEY=xxxx (from Render dashboard)
   └─ API_BASE="https://movie-rec-466x.onrender.com"

URL Structure:
├─ Backend API: https://smart-movie-recommender-9usy.onrender.com/
├─ Frontend:https://smart-movie-recommender-9usy.onrender.com/
└─ Streamlit auto-hosts separate service
```

---

## ERROR HANDLING & RESILIENCE

### 1. TF-IDF Recommendation Failure

```python
Problem: Movie title not in local dataset
├─ get_local_idx_by_title() raises HTTPException 404
└─ Endpoint catches and returns empty list

Solution in /movie/search:
├─ Try: tfidf_recommend_titles(details.title)
├─ Fallback 1: Try with user query string
├─ Fallback 2: Return empty list (no error)
└─ Genre recommendations still returned (never crash)
```

### 2. TMDB API Failure

```python
Problem: TMDB API timeout or error
├─ tmdb_get() raises HTTPException 502
└─ Frontend catches, shows error message

Behavior:
├─ Network timeout → 502 with httpx.RequestError details
├─ TMDB error response → 502 with TMDB error message
└─ User sees: "Search failed: ..." or "Home feed failed: ..."
```

### 3. Cache Invalidation

```
Streamlit caching:
├─ @st.cache_data(ttl=30) on api_get_json()
├─ Caches for 30 seconds (fast autocomplete)
└─ Fresh data every 30 seconds (balance between speed & freshness)

Pickle loading:
├─ @app.on_event("startup")
├─ Loads ONCE when server starts
└─ Persistent in memory (no reload without restart)
```

---

## SECURITY CONSIDERATIONS

### 1. API Key Management

```
✅ Good:
├─ Stored in .env file
├─ Loaded via python-dotenv
├─ Never hardcoded in source
└─ Fails early if missing

⚠️ Exposed:
├─ CORS = ["*"] allows any origin
├─ TMDB API key injected in requests
└─ Not an issue for read-only TMDB access
```

### 2. SQL Injection

```
✅ Not applicable:
├─ No database queries
├─ All data from pickle files
└─ TMDB API uses query params (safe)
```

### 3. File Uploads

```
✅ Not applicable:
├─ No user file uploads
├─ No form submissions
└─ Read-only operations
```

---

## PERFORMANCE OPTIMIZATION

### 1. Sparse Matrices

```
Why scipy.sparse?
├─ 500+ movies, 10,000+ unique terms
├─ Dense matrix: 500 × 10,000 × 8 bytes = 40 MB
├─ Sparse matrix: ~5% non-zero → ~2 MB (5x savings)
└─ Faster computation: O(non_zero) instead of O(n×m)
```

### 2. Caching Strategy

```
Frontend caching:
├─ @st.cache_data(ttl=30) for autocomplete
├─ Prevents duplicate API calls within 30s
└─ User types slowly? Gets cached results

Backend async:
├─ httpx AsyncClient for non-blocking I/O
├─ Multiple TMDB requests in parallel
└─ Don't wait for previous request to finish
```

### 3. Lazy Loading

```
TF-IDF pickle files:
├─ Loaded ONCE at startup (not per request)
├─ Stays in memory
└─ Fast lookups: O(1) for title → index

TMDB API:
├─ Only called when needed
├─ Not cached on backend (fresh data)
└─ Caching on frontend (30s TTL)
```

---

## SCALABILITY & FUTURE IMPROVEMENTS

### Current Limitations

```
1. Single server (pickle files, not distributed)
   ├─ ~500 movies in dataset
   └─ Fits in single machine memory

2. No user authentication
   ├─ Anyone can access
   └─ No personalization

3. No feedback loop
   ├─ Can't improve recommendations based on ratings
   └─ Static model
```

### Potential Enhancements

```
1. Collaborative Filtering
   ├─ Add user ratings database
   ├─ Compute user-user similarity
   └─ Recommend based on similar users

2. Hybrid Recommendation
   ├─ Combine TF-IDF + collaborative
   ├─ Weight by user preferences
   └─ Better accuracy

3. Real-time Model Updates
   ├─ Periodically recompute TF-IDF matrix
   ├─ Add new movies from TMDB
   └─ Store in distributed cache (Redis)

4. User Accounts
   ├─ Save watch history
   ├─ Personalized recommendations
   └─ Favorite lists

5. Microservices Architecture
   ├─ Separate recommendation engine
   ├─ Separate TMDB proxy
   └─ Load balancing

6. Advanced ML Models
   ├─ Neural networks (embeddings)
   ├─ Deep learning (RNNs, transformers)
   └─ More sophisticated similarity
```

---

## TESTING & DEBUGGING

### Local Testing

```bash
# Test API endpoints
curl http://127.0.0.1:8000/health
curl "http://127.0.0.1:8000/home?category=trending"
curl "http://127.0.0.1:8000/movie/id/550"
curl "http://127.0.0.1:8000/tmdb/search?query=batman"
curl "http://127.0.0.1:8000/recommend/tfidf?title=The Dark Knight&top_n=5"

# Test Streamlit
streamlit run app.py --logger.level=debug
```

### Debugging Recommendations

```
Issue: No recommendations for movie X
├─ Check: Is movie in local dataset?
│  └─ /recommend/tfidf?title=X (returns 404 if missing)
│
├─ Check: TF-IDF vector all zeros?
│  └─ Likely: movie name doesn't match exactly
│     └─ Solution: Use /movie/search (TMDB search first)
│
└─ Check: Low similarity scores?
   └─ Movie has unique vocabulary
   └─ Solution: Use genre fallback
```

---

## CONCLUSION

This Movie Recommendation System demonstrates a complete end-to-end machine learning application:

✅ **Data Pipeline**: Notebook → Pickles → Backend
✅ **ML Algorithm**: TF-IDF + Cosine Similarity
✅ **Web Backend**: FastAPI with async TMDB API calls
✅ **Web Frontend**: Streamlit with responsive grid UI
✅ **Deployment Ready**: Heroku/Render compatible
✅ **Error Resilient**: Fallback recommendations + graceful degradation

The architecture is scalable, maintainable, and can be enhanced with collaborative filtering, user accounts, and more sophisticated ML models.

