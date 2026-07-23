
import os
import gradio as gr
import joblib
import pandas as pd
import numpy as np

# Load model and encoder from local files (expected in the same directory as app.py)
model = joblib.load('churn_model_gb.pkl')
encoder = joblib.load('encoder.pkl')

def predict_churn(age, tech_comfort_score, total_num_sessions,
                  gross_total_session_length, active_days,
                  active_quarters, avg_sessions_per_quarter,
                  lifetime_sessions, lifetime_active_days,
                  education, income_level, device_type):
    """
    Predict renewal probability for a Healthy Meals customer.
    """
    # Compute derived features
    avg_session_length_per_session = (
        gross_total_session_length / total_num_sessions if total_num_sessions > 0 else 0
    )
    q4_vs_earlier_ratio = 0.25  # Default assumption for interactive input

    # Numeric features (must match training order)
    numeric_data = pd.DataFrame([{
        'AGE': age,
        'TECH_COMFORT_SCORE': tech_comfort_score,
        'TOTAL_NUM_SESSIONS': total_num_sessions,
        'GROSS_TOTAL_SESSION_LENGTH': gross_total_session_length,
        'ACTIVE_DAYS': active_days,
        'ACTIVE_QUARTERS': active_quarters,
        'AVG_SESSIONS_PER_QUARTER': avg_sessions_per_quarter,
        'AVG_SESSION_LENGTH_PER_SESSION': avg_session_length_per_session,
        'Q4_VS_EARLIER_RATIO': q4_vs_earlier_ratio,
        'LIFETIME_SESSIONS': lifetime_sessions,
        'LIFETIME_ACTIVE_DAYS': lifetime_active_days
    }])

    # Categorical features
    cat_data = pd.DataFrame([{
        'EDUCATION': education,
        'INCOME_LEVEL': income_level,
        'DEVICE_TYPE': device_type
    }])

    # Encode categoricals
    encoded_cats = encoder.transform(cat_data)
    encoded_df = pd.DataFrame(encoded_cats, columns=encoder.get_feature_names_out(['EDUCATION', 'INCOME_LEVEL', 'DEVICE_TYPE']))

    # Combine features
    X_input = pd.concat([numeric_data.reset_index(drop=True), encoded_df.reset_index(drop=True)], axis=1)

    # Predict
    renewal_prob = model.predict_proba(X_input)[0][1]
    churn_prob = 1 - renewal_prob

    # Determine risk level
    if churn_prob < 0.1:
        risk = 'Low'
    elif churn_prob < 0.3:
        risk = 'Medium'
    elif churn_prob < 0.6:
        risk = 'High'
    else:
        risk = 'Very High'

    return f"Renewal Probability: {renewal_prob:.1%}\nChurn Probability: {churn_prob:.1%}\nRisk Level: {risk}"


# Build Gradio Interface
demo = gr.Interface(
    fn=predict_churn,
    inputs=[
        gr.Number(label='Age', value=35),
        gr.Slider(1, 5, step=1, label='Tech Comfort Score', value=3),
        gr.Number(label='Total Sessions (2024)', value=40),
        gr.Number(label='Gross Session Length (2024)', value=1500),
        gr.Number(label='Active Days (2024)', value=3),
        gr.Number(label='Active Quarters (2024)', value=3),
        gr.Number(label='Avg Sessions per Quarter', value=13),
        gr.Number(label='Lifetime Total Sessions (all years)', value=200),
        gr.Number(label='Lifetime Active Days (all years)', value=15),
        gr.Dropdown(['Graduate', 'Post-Graduate', 'High School', 'Other'], label='Education', value='Graduate'),
        gr.Dropdown(['Low', 'Medium', 'High', 'Very High'], label='Income Level', value='Medium'),
        gr.Dropdown(['Desktop-only', 'Multi-device', 'Mobile-only'], label='Device Type', value='Multi-device')
    ],
    outputs=gr.Textbox(label='Prediction'),
    title='Optima Life — Healthy Meals Churn Predictor',
    description='Enter customer features to predict subscription renewal probability.',
    examples=[
        [22, 5, 60, 2500, 4, 4, 15, 300, 20, 'Post-Graduate', 'Very High', 'Multi-device'],
        [45, 2, 5, 100, 1, 1, 5, 50, 8, 'High School', 'Low', 'Desktop-only'],
        [35, 3, 30, 1200, 3, 3, 10, 150, 12, 'Graduate', 'Medium', 'Multi-device']
    ]
)

demo.queue()

if __name__ == '__main__':
    demo.launch(server_name='0.0.0.0', server_port=int(os.environ.get('PORT', 7860)))
