from dash import dcc, html
import pandas as pd
import numpy as np
import plotly.graph_objs as go
from tensorflow.keras.models import load_model
from dash.dependencies import Input, Output, State
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import dash

# Load Dataset
file_path = r"C:\Users\parka\OneDrive\Documents\mfc_eoc_proj\eee_uid\IEA_EDGAR_1970_2023.csv"
df = pd.read_csv(file_path)

available_years = df.columns[2:].tolist()  # ['1970', ..., '2022']

# Load the trained model
combined_model = load_model('mlpnbilstmmcoa_combined_optimized.h5')

# Initialize Dash
external_stylesheets = ['https://stackpath.bootstrapcdn.com/bootstrap/4.5.2/css/bootstrap.min.css']
app = dash.Dash(__name__, external_stylesheets=external_stylesheets)
app.title = "CO₂ Emission Forecasting"

# Layout
app.layout = html.Div([
    html.Div([
        html.H1("🌍 CO₂ Emission Forecasting Dashboard", className="text-center text-white mb-4"),
        html.Div([
            html.Div([
                html.Label("Select Country", className="text-white"),
                dcc.Dropdown(
                    id='country-dropdown',
                    options=[{'label': c, 'value': c} for c in df['Country'].unique()],
                    value='USA',
                    className="mb-3"
                ),
                html.Label("Select Sector", className="text-white"),
                dcc.Dropdown(
                    id='sector-dropdown',
                    options=[],
                    value=None,
                    className="mb-3"
                ),
                html.Label("Select Year", className="text-white"),
                dcc.Slider(
                    id='year-slider',
                    min=1970, max=2023, step=1,
                    marks={year: str(year) for year in range(1970, 2024, 5)},
                    value=2023,
                    className="mb-4"
                ),
                html.Button("Predict", id='predict-button', n_clicks=0, className="btn btn-success btn-block"),
            ], className="col-md-6 offset-md-3"),
        ], className="row"),
    ], id='home-content'),

    html.Div(id='result-content', style={'display': 'none'}, className='text-white mt-4')
], style={'backgroundColor': '#1e1e1e', 'minHeight': '100vh', 'padding': '30px'})


# Update sector dropdown when country is selected
@app.callback(
    Output('sector-dropdown', 'options'),
    Output('sector-dropdown', 'value'),
    Input('country-dropdown', 'value')
)
def update_sector_dropdown(selected_country):
    filtered_df = df[df['Country'] == selected_country]
    sectors = [{'label': s, 'value': s} for s in filtered_df['Sector'].unique()]
    return sectors, sectors[0]['value'] if sectors else None


# Prediction logic
@app.callback(
    Output('home-content', 'style'),
    Output('result-content', 'style'),
    Output('result-content', 'children'),
    Input('predict-button', 'n_clicks'),
    State('country-dropdown', 'value'),
    State('sector-dropdown', 'value'),
    State('year-slider', 'value')
)
def display_results(n_clicks, selected_country, selected_sector, selected_year):
    if n_clicks > 0:
        filtered_df = df[(df['Country'] == selected_country) & (df['Sector'] == selected_sector)]

        if filtered_df.empty:
            return {}, {}, html.Div("No data available for the selected country and sector.")

        # Get emission history (1970–2022)
        y_full = filtered_df.iloc[0, 2:].values.astype(float) / 1000  # Convert to Mt

        # Trim the data to the first 53 years (1970-2022)
        y_full_trimmed = y_full[:-1]  # Exclude 2023

        # Scaling for model input
        scaler_y = MinMaxScaler()
        y_scaled = scaler_y.fit_transform(y_full_trimmed.reshape(-1, 1))

        # Reshape for LSTM input
        X_input = y_scaled.reshape(1, y_scaled.shape[0], 1)  # (1, 53, 1)

        # Predict next year emission
        pred_scaled = combined_model.predict(X_input)
        predicted_emission = scaler_y.inverse_transform(pred_scaled)[0][0]

        # Performance (just to show error on past data)
        y_pred_scaled = combined_model.predict(X_input)
        y_pred = scaler_y.inverse_transform(y_pred_scaled)[0]
        mae = mean_absolute_error([y_full_trimmed[-1]], [y_pred[0]])
        rmse = np.sqrt(mean_squared_error([y_full_trimmed[-1]], [y_pred[0]]))
        rrmse = rmse / np.mean(y_full_trimmed)

        # Plotting
        trace1 = go.Scatter(x=available_years[:-1], y=y_full_trimmed, mode='lines+markers', name='Historical Emissions', line=dict(color='cyan'))
        trace2 = go.Scatter(x=[str(selected_year)], y=[predicted_emission], mode='markers+text',
                            name='Predicted Emission',
                            text=[f'{predicted_emission:.3f} Mt'],
                            textposition='top center',
                            marker=dict(color='red', size=12))

        layout = go.Layout(
            title=f"CO₂ Emission Trend for {selected_country} - {selected_sector}",
            xaxis=dict(title="Year", color='white'),
            yaxis=dict(title="CO₂ Emissions (Mt)", color='white'),
            plot_bgcolor="#1e1e1e",
            paper_bgcolor="#1e1e1e",
            font=dict(color='white'),
            hovermode='closest'
        )

        graph = dcc.Graph(figure={'data': [trace1, trace2], 'layout': layout})

        tips = "🌱 Low emission forecast. Great job!" if predicted_emission < 1 else "⚠️ High forecasted emissions. Consider sustainable practices."

        prediction_output = html.Div([
            html.H3("🔍 Forecast Result", className="mt-4"),
            html.P(f"🌍 Country: {selected_country}"),
            html.P(f"🏭 Sector: {selected_sector}"),
            html.P(f"📅 Year: {selected_year}"),
            html.P(f"🔮 Predicted CO₂ Emission: {predicted_emission:.3f} Mt"),
            html.P(f"📉 MAE: {mae:.3f}"),
            html.P(f"📈 RMSE: {rmse:.3f}"),
            html.P(f"📊 RRMSE: {rrmse:.3f}"),
            graph,
            html.Div(tips, className="mt-3", style={'fontSize': '16px'})
        ])

        return {'display': 'none'}, {'display': 'block'}, prediction_output

    return {'display': 'block'}, {'display': 'none'}, []


# Run the app
if __name__ == '__main__':
    app.run(debug=True)
