# 🎓 VeriGuard AI — College Presentation & Viva Master Guide
> **File Name:** `COLLEGE_GUIDE.md`  
> **Author:** Shivaay Developer (`Shivaay20005`)  
> **Purpose:** College Project Review, External Viva, Presentation, aur Project ko aasaan bhasha me samajhne ke liye complete handbook.

---

## 📑 Index / Table of Contents
1. [30-Second Elevator Pitch (Professors ko kya bolna hai?)](#1-30-second-elevator-pitch)
2. [Problem Statement & Motivation (Ye project kyu banaya?)](#2-problem-statement--motivation)
3. [System Architecture & Working Pipeline (Project kaise kaam karta hai?)](#3-system-architecture--working-pipeline)
4. [Academic 4-Unit Syllabus Mapping (Coursework relevance)](#4-academic-4-unit-syllabus-mapping)
5. [Key Numbers & Results (Jo Viva ke liye yaad rakhne hain)](#5-key-numbers--results-to-remember)
6. [Special Features & Scientific Honesty (Jo is project ko unique banate hain)](#6-special-features--scientific-honesty)
7. [Step-by-Step Live Demo Script (Presentation ke time kya show karna hai)](#7-step-by-step-live-demo-script)
8. [Top 15 Most Expected Viva Questions & Answers](#8-top-15-most-expected-viva-questions--answers)
9. [Honest Limitations & Future Work](#9-honest-limitations--future-work)

---

## 1. ⏱️ 30-Second Elevator Pitch

Agar Viva ya Presentation me Professor pooche: **"Briefly batao tumhara project kya karta hai?"**

> **Aapka Answer (English):**  
> *"VeriGuard AI is an academic integrity tool and detector designed to identify AI-generated essays and source code. Unlike black-box tools like Turnitin, VeriGuard operates locally without external APIs, using a 5-model machine learning ensemble, 16 stylometric features, and forensic checks. It provides explainable, sentence-level attribution heatmaps and bounded confidence bands to minimize false accusations against students."*

> **Simple Hindi me samajhne ke liye:**  
> *"VeriGuard AI ek aisa software hai jo check karta hai ki koi essay ya coding assignment kisi human ne likha hai ya AI (ChatGPT wagairah) se generate kiya gaya hai. Ye sirf ek single percentage nahi fekta, balki sentence-by-sentence highlight karke batata hai ki kaunsa part AI lag raha hai aur kyu (jaise sentence length variance, vocabulary repetition, invisible characters). Isme 5 alag-alag ML models milkar vote karte hain aur ye bilkul offline bina kisi paid API ke chalta hai."*

---

## 2. 🎯 Problem Statement & Motivation

### Real-World Problem:
1. **Academic Dishonesty in LLM Era:** ChatGPT aur modern LLMs aane ke baad assignments aur code copy-paste karna aasan ho gaya hai.
2. **Flaws in Existing Tools (Turnitin, GPTZero):**
   - **Black-Box:** Wo batate nahi ki unhone AI kyu bola.
   - **High False Positive Rate (FPR):** Non-native English speakers (jinme Indian students bhi aate hain) ki writing ko aksar galat tarike se AI bol diya jata hai kyunki unki vocabulary simple hoti hai.
   - **Privacy Issues:** Students ka data third-party US cloud servers par upload hota hai.

### VeriGuard AI ka Solution:
- **Zero Data Leakage:** 100% Local FastAPI backend + Vanilla JS frontend.
- **Low False Positives:** Decision bands (0.65 / 0.80) aur Human-side Relief logic se human false accusations ko **5.19% se ghata kar 0.38%** kar diya gaya hai.
- **Explainability:** Har feature (burstiness, hapax legomena, syllables) ka human average vs AI average user ko dikhaya jata hai.

---

## 3. 🏗️ System Architecture & Working Pipeline

```
[ User Input: Text, .txt, .pdf, .docx, .py, .java, .cpp ]
                           │
                           ▼
               [ 1. Ingestion & Parser ]
        (Extracts raw text; stdlib zipfile/XML for docx, pypdf for pdf)
                           │
                           ▼
                  [ 2. Auto-Router ]
        (Determines mode: 'essay' vs 'code' using syntax heuristics)
                           │
                           ▼
              [ 3. Feature Extraction ]
   ┌─────────────────────────────────────────────────────────┐
   │ Essay: 16 Dense Stylometric Features + TF-IDF (Chi2 400)│
   │ Code:   4 Code Formatting Metrics + TF-IDF (Chi2 1200)  │
   └─────────────────────────────────────────────────────────┘
                           │
                           ▼
             [ 4. Five-Model ML Ensemble ]
   ┌─────────────────────────────────────────────────────────┐
   │ 1. Logistic Regression (L2) ──── [Hybrid View]          │
   │ 2. Decision Tree (depth=14) ──── [Hybrid View]          │
   │ 3. Multinomial Naive Bayes ───── [Sparse TF-IDF Counts] │
   │ 4. Gaussian Naive Bayes ──────── [Scaled Stylometry]    │
   │ 5. K-Nearest Neighbors (k=9) ─── [Cosine on TF-IDF]     │
   └─────────────────────────────────────────────────────────┘
                           │ (Weighted by Validation F1-Score)
                           ▼
                  [ 5. Raw Probability ]
                           │
                           ▼
          [ 6. Forensic Checks & Guardrails ]
   ┌─────────────────────────────────────────────────────────┐
   │ • Human-Side Relief: Max 5% discount for human habits   │
   │ • Formulaic Floor: Lifts obvious chat templates to 80%  │
   │ • Provenance Scan: Detects zero-width & invisible chars │
   │ • Compression & Entropy: zlib/gzip ratio for context    │
   └─────────────────────────────────────────────────────────┘
                           │
                           ▼
           [ 7. Decision Band & Final Output ]
   ┌─────────────────────────────────────────────────────────┐
   │ • < 0.65  : LIKELY HUMAN (Low Risk)                     │
   │ • 0.65 - 0.80 : MIXED / UNCERTAIN (Medium Risk)         │
   │ • >= 0.80 : HIGH AI PROBABILITY (High Risk)             │
   │ • Sentence-Level Attribution Heatmap                    │
   │ • Export Forensic Reports (.txt / .csv)                 │
   └─────────────────────────────────────────────────────────┘
```

---

## 4. 📚 Academic 4-Unit Syllabus Mapping

Agar professor pooche ki **"Syllabus ke concepts kaha implement kiye hain?"**:

| Unit | Topic in Curriculum | VeriGuard AI Implementation | File Reference |
|---|---|---|---|
| **Unit 1** | **Supervised Classification** | Binary classification (`0 = Human`, `1 = AI`), Stratified 80/20 train-test split, Evaluation metrics (Precision, Recall, F1, ROC-AUC, Confusion Matrix). | `src/train.py` |
| **Unit 2** | **Data Preprocessing & Feature Selection** | `StandardScaler` for dense features, `TfidfVectorizer` (sublinear TF, n-grams), `SelectKBest(chi2)` feature reduction. Deliberate removal of PCA/SVD to maintain explainability. | `src/essay_features.py`<br>`src/code_features.py` |
| **Unit 3** | **Optimization & Regularization** | 1. Mini-batch Gradient Descent (`SGDClassifier`) loss curves (loss drops 0.38 $\to$ 0.25).<br>2. L1 vs L2 penalty sweep ($C=0.5$ chosen).<br>3. Decision tree max-depth overfitting curve (depth $>14$ causes train-test divergence). | Live Canvas charts in UI (`gd-canvas`, `reg-canvas`, `tree-canvas`) |
| **Unit 4** | **Classifier Families & Ensembling** | 1. Regularized Linear Model (`LogisticRegression`)<br>2. Recursive Partitioning (`DecisionTreeClassifier`)<br>3. Probabilistic Count Model (`MultinomialNB`)<br>4. Continuous Distribution Model (`GaussianNB`)<br>5. Instance-based Cosine Learner (`KNeighborsClassifier`). | `src/predict.py`<br>`src/config.py` |

---

## 5. 📊 Key Numbers & Results to Remember

Ye exact numbers aapke models ke evaluation report (`models/evaluation_report.json`) se verified hain:

### A. Model Performance on 3,200 Held-Out Test Essays:
- **Best Model:** Logistic Regression (L2)
- **Accuracy:** **91.31%**
- **ROC-AUC:** **0.9649**
- **F1-Score:** **0.9101**
- **Precision:** **94.30%** | **Recall:** **87.94%**

### B. Model Performance on 1,445 Held-Out Test Code Files:
- **Best Model:** Logistic Regression (L2)
- **Accuracy:** **71.56%**
- **ROC-AUC:** **0.7756**
- **F1-Score:** **0.6502**

### C. Training Data Provenance:
- **Essays:** 16,000 balanced rows (8,000 Human from PERSUADE / DAIGT + 8,000 AI from Llama, Mistral, Falcon, GPT).
- **Code:** 7,224 balanced rows from AIGCodeSet (Codeforces human submissions vs Gemini/GPT-generated solutions).

---

## 6. 🛡️ Special Features & Scientific Honesty

College evaluators in points se sabse zyada impress hote hain:

1. **Precision-Favouring Decision Bands (0.65 / 0.80):**
   - Aam models 0.50 cutoff lagate hain. VeriGuard `< 0.65` ko Human, `0.65-0.80` ko Uncertain, aur sirf `>= 0.80` ko High AI bolta hai.
   - **Fayda:** Human students par jhootha ilzaam lagne ka chance **5.19% se drop hokar sirf 0.38%** reh jata hai.
2. **Formulaic Structure Floor:**
   - Agar koi ChatGPT ka raw template paste kare (jaise *"Here is an essay..."*, consecutive 1..10 numbered lists, ya repeated line starters), stylometry confuse ho sakti hai. Formulaic rules score ko instantly minimum **75% ya 80%** floor par utha dete hain.
3. **Human-Side Relief (Wikipedia §11):**
   - Agar genuine human habits (qualifiers, wordiness) maujood hon, to score me se up to 5 points discount milta hai. Par agar AI chat artifacts mil gaye, to relief turant block ho jata hai.
4. **Invisible Character & BIDI Scanner:**
   - Copy-paste kiye gaye zero-width spaces (`\u200b`, `\ufeff`) aur hidden unicode watermarks detect karta hai. Devanagari ZWJ/ZWNJ jaise natural language characters ko safe classify karta hai.
5. **No Blind Feature Dumping (Ablation Rigor):**
   - Compression ratio aur 21 surface tells ko model ka direct input nahi banaya gaya, kyunki ablation test ne dikhaya ki wo sirf document length ke proxies the. Unhe sirf **visual evidence** ke roop me dikhaya jata hai.

---

## 7. 🚀 Step-by-Step Live Demo Script

Viva ya presentation me project dikhate waqt ye steps follow karein:

### Step 1: Server Start Karein
Terminal me run karein:
```powershell
.\scripts\run.ps1
```
Browser me open karein: `http://127.0.0.1:8000`

### Step 2: Human Essay Demo (Expected: Green / Likely Human)
- Top menu me **"Load an example"** par click karein aur `sample_essay.txt` load karein.
- **Analyze** dabayein.
- **Result:** Score low aayega (~2-10%, **LIKELY HUMAN**).
- **Explain karein:** *"Sir, yahan high burstiness aur natural sentence variance hai, isliye model ne isko human classify kiya."*

### Step 3: AI Essay Demo (Expected: Red / High AI Probability)
- Load karein `sample_essay_ai.txt`.
- **Result:** Score high aayega (>90%, **HIGH AI PROBABILITY**).
- **Sentence Tab:** Heatmap dikhayein jahan red highlights dikhayenge ki kin specific sentences ne score pull kiya.

### Step 4: Formulaic Catch Demo (The Killer Feature)
- Load karein `data/regression/numbered_ai_essay.txt`.
- **Result:** Score **80.00%** aayega.
- **Explain karein:** *"Sir, aam stylometry is essay ko 32% human bolti kyunki isme short simple sentences hain. Lekin hamare Formulaic Floor ne detect kiya ki isme numbered list aur chatbot preamble hai, isliye score automatically 80% floor par lock ho gaya."*

### Step 5: Code Demo
- Mode switch karein **Code** par, paste karein `data/samples/sample_code_ai.py`.
- Dikhayein ki line-by-line attribution aur comment/indentation consistency kaise score hoti hai.

### Step 6: Reports & Metrics
- **"Download report"** par click karke `.txt` ya `.csv` forensic report dikhayein.
- **"Accuracy" tab** open karke live Canvas graphs (Learning Curve, L1/L2 Sweep, Overfitting Curve) dikhayein.

---

## 8. ❓ Top 15 Most Expected Viva Questions & Answers

### Q1: Is this tool 100% proof that a student cheated?
> **Answer:** **No, absolutely not.** Humara tool ek **probabilistic signal** provide karta hai, legal proof nahi. Report par clearly likha aata hai: *"The score is a probabilistic signal, not proof of misconduct."* Iska use triage (initial screening) ke liye hona chahiye, direct punishment ke liye nahi.

### Q2: Why did you use 5 models instead of just 1 best model (Logistic Regression)?
> **Answer:** Alag-alag models ki inductive bias alag hoti hai. Multinomial Naive Bayes word frequency par strong hai, Gaussian Naive Bayes continuous stylometry par, Decision Tree non-linear feature interactions pakadta hai, aur KNN local neighborhood similarity dekhta hai. Unka weighted ensemble kisi ek model ke bias ya blind spot ko protect karta hai.

### Q3: Why didn't you use Deep Learning / Transformers like BERT or GPT?
> **Answer:** 
> 1. **Resource Efficiency & Latency:** Transformers ko GPU chahiye hota hai aur inference slow hoti hai. Humara tool 100-200ms me CPU par chalta hai.
> 2. **Explainability:** BERT ke andar 110M+ parameters black-box hote hain. Humare linear aur tree models me hum har feature ka exact contribution percentage calculate karke dikha sakte hain.
> 3. **Environmental & Deployment Cost:** Lightweight hone ki wajah se ye kisi bhi low-end college server ya laptop par chal sakta hai.

### Q4: Why did you remove PCA and SVD?
> **Answer:** Earlier version me PCA tha, lekin humne use intentionally remove kar diya. Jab aap 16 named features ko 2 latent components me compress kar dete hain, to aap user ko ye nahi bata sakte ki *"Sentence burstiness ki wajah se score bada ya buzzword density ki wajah se"*. TF-IDF ke sparse nature ko linear models bina projection ke effectively handle kar lete hain.

### Q5: What is "Burstiness" and "Perplexity"?
> **Answer:**
> - **Burstiness:** Sentence length aur structure ki variation. Humans kabhi chhota sentence likhte hain, kabhi lamba aur complex (High Burstiness). AI models generally ek uniform rhythm aur consistent length me likhte hain (Low Burstiness).
> - **Perplexity:** Text ki unpredictability. AI text highly predictable hota hai (Low Perplexity), jabki human text me unusual word pairings hote hain.

### Q6: What is "Type-Token Ratio" (TTR) and "Hapax Legomena"?
> **Answer:**
> - **Type-Token Ratio (TTR):** Unique words divided by total words. Ye vocabulary richness ko measure karta hai.
> - **Hapax Legomena Ratio:** Wo words jo pure document me sirf ek hi baar aate hain. Humans naturally ek baar aane wale specific words zyada use karte hain compared to AI.

### Q7: Why is code detection accuracy (71.5%) lower than essay accuracy (91.3%)?
> **Answer:** Source code inherently constrained aur structured hota hai. Keywords (`for`, `while`, `if`) aur formatting standards (PEP8) humans aur AI dono follow karte hain. Iske alawa competitive programming code bina comments ke bhi human ho sakta hai. Humne code me deliberate parser use nahi kiya taaki C++, Java, JS sab chal sakein, jo ek conscious trade-off hai.

### Q8: What happens if a student uses an AI Humanizer / Paraphraser (like QuillBot)?
> **Answer:** Paraphrasers vocabulary swap karte hain aur grammar alter karte hain. Ye basic TF-IDF ko fool kar sakte hain, lekin VeriGuard ke pass **Invisible character detection** (jo web tool copy-paste artifacts pakadta hai), **Compression entropy**, aur **Punctuation skeleton analysis** hai jo superficial paraphrasing ke baad bhi traces detect kar lete hain.

### Q9: What is the 30-word floor rule?
> **Answer:** 30 words se kam text par statistical stylometry (jaise burstiness ya TTR) fail ho jati hai kyunki 1-2 words pure calculation ko distort kar dete hain. False accusations se bachne ke liye system 30 words se kam text ko analyze karne se saaf mana kar deta hai.

### Q10: How do you extract .docx files without python-docx?
> **Answer:** Ek `.docx` file asal me ek zipped folder hota hai jisme XML files hoti hain. Hum Python ke standard library module `zipfile` se `word/document.xml` read karte hain aur `xml.etree.ElementTree` se text paragraphs parse kar lete hain. Zero external dependency.

### Q11: How is the final ensemble score calculated?
> **Answer:** Har model ka probability output liya jata hai aur use validation set par achieve hue **F1-score se weight** kiya jata hai:
> $$\text{Score} = \frac{\sum (P_i \times \text{F1}_i)}{\sum \text{F1}_i}$$
> Iske baad agar applicable ho to human relief deduct hota hai ya formulaic floor apply hota hai.

### Q12: Why are Decision Bands set at 0.65 and 0.80 instead of standard 0.50?
> **Answer:** Binary 0.50 threshold par 5.19% human essays galat flag ho rahe the. Academic integrity me **False Positive Rate (FPR) ko minimize karna primary goal hota hai** taaki kisi innocent student par cheat karne ka aarop na lage. 0.80 threshold par FPR 0.38% ho jata hai.

### Q13: What are Era-Tagged Buzzwords?
> **Answer:** AI models ka vocabulary usage samay ke sath badla hai. 2023 me *delve*, *tapestry*, *testament* common the, 2024 me *fostering*, *align with* shuru hue, aur 2026 me *leverage*, *multifaceted*. Humne inko era ke hisaab se tag kiya hai taaki purane lexicon par current text ko misclassify na kiya jaye.

### Q14: How does the sentence attribution heatmap work?
> **Answer:** Logistic regression ke feature weights ($w$) aur scaled features ($z$) ka dot product $w \cdot z$ har individual sentence par calculate hota hai. Iske baad document logit se shift calculate karke sentence scores ko calibrate kiya jata hai taaki heatmap aur overall document score me kabhi contradiction na ho.

### Q15: How can this project be deployed in real life?
> **Answer:** Isme `Dockerfile` aur `render.yaml` pehle se included hain. Isko single Docker container me AWS, Render ya local university intranet server par bina kisi GPU ya paid license ke deploy kiya ja sakta hai.

---

## 9. ⚠️ Honest Limitations & Future Work

Examiner ke samne honest rehna high marks dilata hai:
1. **Short Text & Poetry:** Poetry, songs, creative metaphors aur conversational chat model ke target distribution se bahar hain.
2. **Heavy Multi-Turn Editing:** Agar human ne AI draft ko 50% rewrite kar diya hai, to score uncertain band (65-80%) me aayega, jo ki hybrid text ki genuine reality hai.
3. **Future Roadmap:**
   - Multi-language AST parsing using Tree-sitter for code.
   - Fine-tuned lightweight Small Language Model (SLM) for adversarial paraphrasing resistance.

---

**Made with academic discipline, verifiable math, and clean code.**  
*VeriGuard AI Team — 2026*
