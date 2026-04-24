# Emotion Intelligence Engine: Sentiment & Intensity Modeling for Customer Experience Optimization

## 1. Problem & User
Businesses struggle to understand the *nuance* of customer feedback—knowing only "positive/negative" is not enough. This project builds an engine to detect **emotion categories and their intensity** from text, helping brands prioritize high-impact customer interactions. Primary users: product managers, customer success teams, and marketing analysts.

## 2. Data 
- **Source**: Emotions Dataset for NLP (Kaggle, by Praveen)
  https://www.kaggle.com/datasets/praveengovi/emotions-dataset-for-nlp
- **Access Date**: April 24, 2026
- **Key Fields**: 
  - `text`: Raw customer/social media comments
  - `label`: 6 core emotion categories (joy, sadness, anger, fear, love, surprise)
  - `intensity`: VADER-derived sentiment strength (0–1 scale)

## 3. Methods 
1. **Setup & Data Loading**: Install dependencies (VADER, Transformers, PyTorch), concatenate train/val/test splits, and clean the raw dataset.
2. **Text Preprocessing**: Normalize text (lowercase, strip whitespace) and map categorical emotion labels to integers.
3. **Emotion Intensity Calculation**: Use VADER SentimentIntensityAnalyzer to compute absolute compound scores as emotion intensity.
4. **EDA & Visualization**: 
   - Pie chart: Emotion class distribution
   - Bar chart: Average intensity per emotion
   - Box plot: Intensity variance across categories
   - Histogram: Global intensity score distribution
5. *(Extension-ready)* BERT-based classification model (in progress) for emotion prediction.

## 4. Key Findings 
- **Dominant Emotions**: Joy (33.8%) and sadness (29.0%) account for nearly 2/3 of all text samples, reflecting common customer sentiment patterns.
- **Intensity Hierarchy**: Joy has the highest average emotion intensity (~0.58), followed by love (~0.55), while fear shows the lowest intensity (~0.40).
- **Emotion Variance**: Positive emotions (joy, love) exhibit wider intensity spreads, indicating more varied expression of positive sentiment compared to negative emotions like sadness.
- **Global Intensity Trend**: Most samples fall in the 0.4–0.8 intensity range, with few extremely low-intensity (near 0.0) texts, showing most emotional expressions are moderate-to-strong.

## 5. How to run
1. Clone/download the repository
2. Install dependencies:
   ```bash
   pip install vaderSentiment torch transformers pandas numpy scikit-learn matplotlib seaborn -i https://pypi.tuna.tsinghua.edu.cn/simple

## 6. Limitations & next steps
### Limitations
- VADER intensity scores are rule-based and may not capture nuanced context or sarcasm.
- The dataset is limited to 6 emotions and English-only text.

### Next Steps
- Train a fine-tuned BERT model to predict emotion labels directly from text.
- Extend to multi-language support and domain-specific fine-tuning (e.g., e-commerce reviews, social media).
- Build a simple dashboard for business users to upload bulk text and view emotion reports.
