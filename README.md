<div align="center">
  <img src="assets/content/images/numPY_thumbnail-01.png" alt="NumPy Introduction" width="40%" />
</div>

# Introduction to Numerical Analysis Using NumPy

NumPy is the numerical computing backbone of Python's data science and machine learning ecosystem. This repository teaches you how to create, manipulate, and operate on NumPy arrays - the foundational skill required before working with Pandas, Matplotlib, Scikit-Learn, TensorFlow, or PyTorch.

---

## Learning Objectives

By the end of this material, you will be able to:

- Create NumPy arrays from scratch and from existing data
- Construct multi-dimensional arrays (ndarrays) and understand their shape and dtype
- Index, slice, and filter arrays using boolean masks
- Apply element-wise and aggregate array operations
- Understand array broadcasting and when it applies
- Apply NumPy to a real dataset for exploratory data analysis
- Implement a linear prediction (ordinary least squares) using only NumPy

---

## File Dictionary

| File | Type | Description |
|------|------|-------------|
| `01_intro_numerical_analysis_using_numpy.ipynb` | Notebook | Main lesson - covers array creation, operations, slicing, broadcasting, and an OLS prediction example |
| `assets/homeworks/intro_numerical_analysis_using_numpy_homework.ipynb` | Notebook | Practice exercises covering Parts 1-4 of the main lesson |
| `assets/data/df_google.csv` | CSV | Google daily stock prices (open, high, low, close, volume) for 2018 |
| `assets/data/df_apple.csv` | CSV | Apple daily stock prices (open, high, low, close, volume) for 2018 |
| `assets/data/storage.csv` | CSV | Two-column dataset used for array operation examples |
| `assets/content/images/` | Images | Illustrations and diagrams referenced in the notebooks |

---

## Workflow

```
  Clone repo
      |
      v
  Install dependencies (requirements.txt)
      |
      v
  Open 01_intro_numerical_analysis_using_numpy.ipynb
      |
      +---> Part 1: Array Creation (1D, 2D, special arrays)
      |
      +---> Part 2: Access, Manipulation, and Operations
      |         |
      |         +---> Slicing and Indexing
      |         +---> Array Operations
      |         +---> (Optional) Broadcasting
      |         +---> (Optional) OLS Prediction
      |
      +---> Part 3: Wrap-Up and Next Steps
      |
      v
  Complete assets/homeworks/intro_numerical_analysis_using_numpy_homework.ipynb
```

---

## Step-by-Step Walkthrough

### Part 1 - Array Creation

NumPy arrays differ from Python lists in two key ways: every element shares the same data type (enabling vectorized C-speed operations), and they support multi-dimensional structure natively. The notebook starts by showing how to build arrays from literals, from ranges (`np.arange`), from linspace (`np.linspace`), and from special constructors (`np.zeros`, `np.ones`, `np.eye`). Understanding shape and dtype early prevents nearly every shape-mismatch error you will encounter later.

### Part 2 - Access, Manipulation, and Operations

Array slicing uses the `[start:stop:step]` syntax extended to multiple dimensions. The notebook walks through 1D slices first, then 2D row/column selection, then boolean masking - which lets you filter by condition without writing a loop. Operations section covers element-wise arithmetic (`+`, `-`, `*`, `/`, `**`) and aggregate functions (`np.sum`, `np.mean`, `np.std`). The optional broadcasting section explains why `array + scalar` and `(3,1) + (1,4)` arrays work correctly without copying data.

### Part 3 - Practical Application

The OLS (ordinary least squares) section applies everything learned: generate synthetic x and y data, compute expected values and covariances by hand using NumPy operations, derive the slope and intercept, predict y values, and compute RMSE. This gives you a complete numerical workflow entirely in NumPy - no Scikit-Learn needed - which builds intuition that transfers directly to understanding how ML libraries work under the hood.

---

## How to Run

```bash
# 1. Clone this repository
git clone https://github.com/ehcastroh-teach/NumPy_Introduction.git
cd NumPy_Introduction

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch JupyterLab
jupyter lab

# 4. Open the main notebook
#    01_intro_numerical_analysis_using_numpy.ipynb

# 5. Run all cells from top to bottom:
#    Kernel --> Restart Kernel and Run all Cells
```

---

## Key Concepts Glossary

| Term | Definition |
|------|------------|
| **ndarray** | NumPy's core n-dimensional array object - a fixed-type, fixed-size block of memory |
| **shape** | A tuple describing an array's dimensions, e.g., `(3, 4)` for 3 rows and 4 columns |
| **dtype** | The data type of all elements in an array (e.g., `float64`, `int32`) |
| **vectorization** | Applying an operation to every element of an array without a Python loop |
| **broadcasting** | NumPy's rule for applying operations between arrays of different but compatible shapes |
| **boolean mask** | An array of True/False values used to select elements that meet a condition |
| **axis** | A dimension along which an operation is applied; axis=0 is rows, axis=1 is columns |
| **dot product** | A matrix multiplication operation: `np.dot(A, B)` or `A @ B` |
| **linspace** | `np.linspace(start, stop, n)` - generates `n` evenly spaced values between start and stop |
| **arange** | `np.arange(start, stop, step)` - generates values like Python `range` but returns an ndarray |
| **RMSE** | Root Mean Squared Error - the square root of the average squared difference between predicted and actual values |

---

## Further Reading

- NumPy User Guide and API Reference
- NumPy Array Programming (Real Python)
- Python NumPy Tutorial for Beginners (freeCodeCamp.org)
- Introduction to Numerical Computing with NumPy (SciPy Conference talk by Alex Chabot-Leclerc)
- Python Data Science Handbook (chapter on NumPy)

---

## Credits and Acknowledgements

Notebook structure and exercises adapted from the Data-X open curriculum. Stock data (`df_google.csv`, `df_apple.csv`) sourced from publicly available historical price records. OLS example inspired by foundational numerical methods teaching materials.

---

## Contact

<div align="center">
  <img src="images/thumbnails/ehcastroh_teach_banner_flower.png" alt="ehcastroh" width="90" style="border-radius: 50%;" />

  <sub>ehcastroh</sub>

  <a href="https://github.com/ehcastroh">GitHub</a> · <a href="https://www.linkedin.com/in/ehcastroh/">LinkedIn</a>
</div>
