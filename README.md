# **Graph Correlation Testing — Illustrative Examples**

This repository provides **demonstration scripts** and **sample data** showcasing the framework for testing **correlation between structure and labels** in graphs.

---

## **Contents**

1. **`cora_script.py`**  
   Runs the joint correlation test on the **Cora citation network**.  
   Uses:  
   - **`cora.content`** — node features and class labels  
   - **`cora.cites`** — citation edges between papers  

2. **`er_synthetic.py`**  
   Example on **synthetic Erdős–Rényi graphs**, illustrating the theoretical baseline.

3. **`proteins.py`**  
   Example on **protein structure networks**, applying the same correlation framework to real biological graphs.

4. **`resinet/`** and **`structures_all/`**  
   Contain **small representative subsets** of the full protein datasets, included **for demonstration only**.

---

## **Usage**

Each script runs independently and produces indicative plots or tables illustrating the testing workflow.  
For **`cora_script.py`**, ensure that **`cora.content`** and **`cora.cites`** are in the same directory.


