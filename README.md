<div align="center">
  <img src="assets/content/images/numPY_thumbnail-01.png" alt="NumPy Introduction" width="40%" />
</div>

# Introduction to Numerical Analysis Using NumPy

NumPy is the numerical computing backbone of Python's data science and machine learning ecosystem. This repository teaches you how to create, manipulate, and operate on NumPy arrays - the foundational skill required before working with Pandas, Matplotlib, Scikit-Learn, TensorFlow, or PyTorch. You will progress from basic array construction through indexing, boolean masking, and element-wise math, then apply everything to a real stock-price dataset and implement an ordinary least squares predictor entirely in NumPy, with no ML library required.

Open `01_intro_numerical_analysis_using_numpy.ipynb` first, then the homework in `assets/homeworks/`. You can read the notebooks on GitHub without installing anything.

---

## Learning Objectives

By the end of this material, you will be able to:

- Create NumPy arrays from Python literals, ranges (`np.arange`), evenly spaced sequences (`np.linspace`), and special constructors (`np.zeros`, `np.ones`, `np.eye`)
- Construct multi-dimensional arrays (ndarrays) and reason about their shape and dtype
- Index and slice arrays in one and two dimensions, including row and column selection
- Apply fancy indexing - selecting arbitrary elements using an integer array
- Filter arrays with boolean masks instead of explicit Python loops
- Join and split arrays using `np.append`, `np.concatenate`, `np.split`, and reshaping
- Apply element-wise arithmetic and universal function methods (`reduce`, `accumulate`, `outer`)
- Use aggregate functions (`np.sum`, `np.mean`, `np.std`, `np.var`) along arbitrary axes
- Explain why NumPy arrays outperform Python lists in size, speed, and functionality
- Apply broadcasting rules to operate on arrays of different but compatible shapes
- Load a CSV directly into a NumPy array with `np.genfromtxt` and explore it numerically
- Derive and implement ordinary least squares (OLS) regression from scratch using NumPy matrix operations

---

## Data / File Dictionary

| File | Type | Description |
|------|------|-------------|
| `01_intro_numerical_analysis_using_numpy.ipynb` | Notebook | Main lesson - Part 0: motivation; Part 1: array creation; Part 2: indexing, operations, broadcasting, OLS; Part 3: next steps |
| `assets/homeworks/intro_numerical_analysis_using_numpy_homework.ipynb` | Notebook | Graded exercises covering arrays and operations (Section 1), boolean masking (Section 2), EDA with Google stock data (Section 3), and OLS from scratch (Section 4) |
| `assets/data/df_google.csv` | CSV | Google daily stock prices (open, high, low, close, volume) for calendar year 2018 |
| `assets/data/df_apple.csv` | CSV | Apple daily stock prices (open, high, low, close, volume) for calendar year 2018 |
| `assets/data/storage.csv` | CSV | Two-column synthetic dataset (columns `a` and `b`) used for array operation demonstrations |
| `pyproject.toml` / `uv.lock` | Config | Pinned dependencies; install with `uv sync` |
| `assets/content/images/` | Images | Diagrams and visual aids referenced inline in the notebooks |

---

## Workflow Diagram

```
Clone repo
    |
    v
Install dependencies (uv sync)
    |
    v
Open 01_intro_numerical_analysis_using_numpy.ipynb
    |
    +---> Part 0: Why NumPy? - motivation and performance context
    |
    +---> Part 1: Array Creation
    |         |
    |         +---> 1.1 Introducing NumPy arrays (ndarray, dtype, shape)
    |         +---> 1.2 Array construction from literals and NumPy functions
    |         +---> 1.3 Multi-dimensional arrays
    |
    +---> Part 2: Access, Manipulation, Operations
    |         |
    |         +---> 2.1 Array indexing, slicing, fancy indexing, boolean masks
    |         +---> 2.2 Array math, manipulation routines, methods, ufunc methods
    |         +---> 2.3 (Optional) NumPy arrays vs. Python lists
    |         +---> 2.4 (Optional) Broadcasting
    |         +---> 2.5 (Optional) OLS prediction application
    |
    +---> Part 3: Wrap-Up and Next Steps
    |
    v
Complete assets/homeworks/intro_numerical_analysis_using_numpy_homework.ipynb
    |
    +---> Section 1: Arrays and operations
    +---> Section 2: Boolean masking
    +---> Section 3: EDA with Google stock data
    +---> Section 4: OLS from scratch
```

---

## Step-by-Step Walkthrough

### Part 0 - Why NumPy?

Python lists are flexible but slow for numerical work because the interpreter re-evaluates types and allocates objects for every element on every operation. The motivation section makes this concrete: the same computation that takes milliseconds on an ndarray takes orders of magnitude longer on a plain list. Understanding this gap matters because every downstream library - Pandas, Scikit-Learn, PyTorch - uses NumPy arrays internally, so building intuition here transfers directly.

### Part 1.1 - Introducing NumPy Arrays

Before constructing arrays, the notebook establishes the two properties that make ndarrays fast: homogeneous dtype (every element is the same type, stored in contiguous memory) and fixed dimensionality. The dtype discussion comes early because type coercion errors (storing a float into an int array silently truncates the value) are one of the most common bugs new NumPy users encounter.

### Part 1.2 - Array Construction

The notebook introduces two construction routes side by side: passing Python literals to `np.array` and using NumPy's own generators (`np.arange`, `np.linspace`, `np.zeros`, `np.ones`, `np.eye`). Showing both routes matters because real workflows mix them - you may receive data as a Python list and generate a synthetic feature vector from a NumPy constructor in the same cell.

### Part 1.3 - Multi-Dimensional Arrays

2D arrays are introduced here because they are the natural representation of tabular data and the required input shape for matrix operations. The shape tuple is emphasized as the single piece of information you need to check before any operation: mismatched shapes are the most frequent source of errors in all NumPy-based code.

### Part 2.1 - Indexing, Slicing, and Boolean Masks

Array slicing extends Python's `[start:stop:step]` to multiple dimensions. The notebook first shows 1D slices, then 2D row-and-column selection, then explains that a slice returns a *view* of the original data rather than a copy - modifying the slice modifies the original. Integer array indexing (fancy indexing) is then shown as the alternative that always returns a copy and allows selecting non-contiguous elements. Boolean masking is introduced last because it is the highest-level pattern: write a condition, get an array of True/False values, use it as an index. This eliminates loops from filtering tasks entirely.

### Part 2.2 - Array Operations and Universal Functions

Element-wise arithmetic (`+`, `-`, `*`, `/`, `**`) is the default behavior for same-shape arrays - unlike MATLAB, `*` is not matrix multiplication. Aggregate functions (`np.sum`, `np.mean`, `np.std`) accept an `axis` argument that controls whether reduction happens along rows or columns, a subtlety that trips up beginners when they first work with 2D data. The section on universal function methods (`reduce`, `accumulate`, `reduceat`, `outer`) shows how ufuncs compose, which is the foundation for writing NumPy code that avoids Python loops even in complex aggregation scenarios.

### Part 2.3 (Optional) - NumPy Arrays vs. Python Lists

Memory layout explains the performance gap: a Python list stores pointers to boxed objects scattered in memory, while an ndarray stores raw values in a single contiguous block. This section also covers the pass-by-reference behavior of NumPy arrays: `x = y` does not copy the array, so unintended mutations are possible. Knowing when to call `.copy()` prevents a class of silent bugs.

### Part 2.4 (Optional) - Broadcasting

Broadcasting is why you can add a scalar to an array, or add a `(3, 1)` column vector to a `(1, 4)` row vector, without writing a loop or manually reshaping. NumPy follows two rules: dimensions are compared from the trailing end, and a dimension of size 1 is stretched to match the other dimension without copying data. Broadcasting errors are common in deep learning code, so building the mental model here pays dividends when working with model inputs and weight tensors.

### Part 2.5 (Optional) - OLS Prediction

This section ties together every concept from Parts 1 and 2. The OLS derivation uses matrix algebra to find the weight vector `W_ols = (X^T X)^{-1} X^T Y`. Implementing it in NumPy requires array construction, transposition (`.T`), matrix multiplication (`@` or `np.dot`), inversion (`np.linalg.inv`), and computing RMSE as `np.sqrt(np.mean((y - y_pred)**2))`. No Scikit-Learn is used, which makes every intermediate result visible and builds the intuition for how higher-level libraries implement the same computation under the hood.

### Homework

The homework reinforces all four areas in sequence: building and reshaping arrays (including a dot product exercise that requires understanding of transpose), boolean masking on cosine values, loading `df_google.csv` with `np.genfromtxt` and plotting the closing-price time series, and deriving OLS slope and intercept by hand from variance and covariance statistics. The structure mirrors the main lesson so that each exercise has a direct reference to follow.

---

## How to Run

Prerequisites: [Nix](https://nixos.org/download) with flakes enabled.

This repo's Python environment is fully project-local - a `flake.nix` devShell provides Python and `uv`, and `uv` installs every dependency pinned in `pyproject.toml`/`uv.lock` into a `.venv` inside this directory. Nothing is installed system-wide.

```bash
# 1. Clone this repository
git clone https://github.com/ehcastroh-teach/NumPy_Introduction.git
cd NumPy_Introduction

# 2. Enter the project's dev shell - this also runs `uv sync` automatically
# the first time, creating .venv with every pinned dependency installed
nix develop

# 3. Launch JupyterLab
uv run jupyter lab

# 4. Open the main notebook and run all cells top to bottom:
#    01_intro_numerical_analysis_using_numpy.ipynb
#    Kernel --> Restart Kernel and Run All Cells

# 5. After completing the main notebook, open and attempt the homework:
#    assets/homeworks/intro_numerical_analysis_using_numpy_homework.ipynb
```

If you don't use Nix, any Python 3.12+ environment with `uv` installed works the same way: run `uv sync` in place of `nix develop` and use the `uv run ...` commands above unchanged.

---

## Key Concepts Glossary

| Term | Definition |
|------|------------|
| **ndarray** | NumPy's core n-dimensional array object - a fixed-type, fixed-size contiguous block of memory that supports vectorized operations |
| **shape** | A tuple describing an array's dimensions, e.g., `(3, 4)` means 3 rows and 4 columns |
| **dtype** | The data type shared by every element in an array, e.g., `float64` or `int32`; mixing types causes silent coercion |
| **vectorization** | Applying an operation to every element of an array using compiled C code instead of a Python loop, making it orders of magnitude faster |
| **broadcasting** | NumPy's rule for operating on arrays with different but compatible shapes by logically expanding size-1 dimensions without copying data |
| **view** | A slice of an array that shares the same memory as the original; modifying the view modifies the original |
| **fancy indexing** | Selecting array elements using an integer array or list of indices; always returns a copy, unlike slice-based indexing |
| **boolean mask** | An array of True/False values used to select elements that satisfy a condition, eliminating the need for explicit loops |
| **axis** | A numbered dimension along which an operation is applied; axis=0 runs along rows (reducing to one value per column), axis=1 along columns |
| **ufunc** | A universal function that operates element-wise on arrays and supports broadcasting; examples include `np.add`, `np.sqrt`, `np.cos` |
| **OLS** | Ordinary Least Squares - a method for fitting a linear model by minimizing the sum of squared differences between predicted and actual values; the closed-form solution is `W = (X^T X)^{-1} X^T Y` |
| **RMSE** | Root Mean Squared Error - the square root of the average squared prediction error; a common metric for evaluating regression models |
| **genfromtxt** | `np.genfromtxt(file, delimiter, skip_header)` - loads tabular text data directly into an ndarray without requiring Pandas |

---

## Further Reading

- NumPy User Guide and API Reference
- NumPy Array Programming (Real Python)
- Python NumPy Tutorial for Beginners (freeCodeCamp.org)
- Introduction to Numerical Computing with NumPy (SciPy Conference)
- Python Data Science Handbook - NumPy chapter
- NumPy Broadcasting Documentation

---

## Credits and Acknowledgements

Stock data (`df_google.csv`, `df_apple.csv`) sourced from publicly available historical price records. OLS example inspired by foundational numerical methods teaching materials.

Developed in connection with UC Berkeley Data-X; the stock price CSVs in `assets/data/` (`df_google.csv`, `df_apple.csv`) originate from the Data-X course materials.

---

## License

Code is licensed under MIT (see `LICENSE`). Lesson text, diagrams and images are licensed under CC BY 4.0 (see `LICENSE-CONTENT`). Third-party data and materials stay under their original terms, noted in Credits.

---

## Contact and feedback

These materials are actively maintained. Bug reports and suggestions belong on the relevant repository's issue tracker. For anything about the organization itself - new topics, collaboration, general feedback - reach out via web site or LinkedIn.

<div align="center">
  <img src="images/thumbnails/ehcastroh_teach_banner_flower.png" alt="ehcastroh" width="90" style="border-radius: 50%;" />

  <a href="https://www.ehcastroh.me">Web</a> · <a href="https://www.linkedin.com/in/ehcastroh/">LinkedIn</a>
</div>

<br>
