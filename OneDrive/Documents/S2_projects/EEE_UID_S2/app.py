import dash
from dash import dcc, html
from dash.dependencies import Input, Output, State
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import plotly.graph_objs as go

# Load Dataset
file_path = r"C:\Users\parka\OneDrive\Documents\mfc_eoc_proj\eee_uid\IEA_EDGAR_1970_2023.csv"
df = pd.read_csv(file_path)

# Extract available years
available_years = df.columns[2:].tolist()

# Initialize Dash
external_stylesheets = ['https://stackpath.bootstrapcdn.com/bootstrap/4.5.2/css/bootstrap.min.css']
app = dash.Dash(__name__, external_stylesheets=external_stylesheets)

# Layout
app.layout = html.Div([
    html.H1("🌍 CO₂ Emission Forecasting", style={
        'textAlign': 'center',
        'color': '#00f2ff',
        'fontSize': '48px',
        'fontWeight': 'bold',
        'textShadow': '0 0 10px #00f2ff',
        'marginBottom': '40px',
        'fontFamily': 'Segoe UI, sans-serif'
    }),

    html.Div(id='home-content', children=[
        html.Div([
            html.Label("Select Country:", style={'fontWeight': 'bold', 'color': '#ffffff'}),
            dcc.Dropdown(
                id='country-dropdown',
                options=[{'label': c, 'value': c} for c in df['Country'].unique()],
                value=df['Country'].unique()[0],
                style={
                    'marginBottom': '10px',
                    'backgroundColor': '#ffffff',
                    'color': 'black',
                    'borderRadius': '5px',
                    'border': '2px solid #00f2ff',
                    'padding': '5px'
                }
            ),

            html.Label("Select Sector:", style={'fontWeight': 'bold', 'color': '#ffffff'}),
            dcc.Dropdown(
                id='sector-dropdown',
                options=[],
                value=None,
                style={
                    'marginBottom': '10px',
                    'backgroundColor': '#ffffff',
                    'color': 'black',
                    'borderRadius': '5px',
                    'border': '2px solid #00f2ff',
                    'padding': '5px'
                }
            ),

            html.Label("Select Year for Prediction:", style={'fontWeight': 'bold', 'color': '#ffffff'}),
            dcc.Slider(
                id='year-slider',
                min=int(available_years[0]),
                max=int(available_years[-1]) + 5,
                step=1,
                marks={str(year): str(year) for year in range(int(available_years[0]), int(available_years[-1]) + 6, 5)},
                value=int(available_years[-1])
            ),

            html.Button("🔍 Predict", id='predict-button', n_clicks=0, style={
                'marginTop': '30px',
                'width': '100%',
                'background': 'linear-gradient(to right, #00f2ff, #00ff6c)',
                'color': 'black',
                'fontWeight': 'bold',
                'fontSize': '18px',
                'padding': '12px',
                'borderRadius': '8px',
                'border': 'none',
                'boxShadow': '0 0 10px #00ffcc'
            })
        ], style={
            'width': '90%',
            'maxWidth': '600px',
            'margin': 'auto',
            'padding': '30px',
            'background': 'rgba(0, 0, 0, 0.7)',
            'borderRadius': '20px',
            'boxShadow': '0 0 20px rgba(0, 255, 255, 0.3)',
            'backdropFilter': 'blur(10px)'
        }),
    ]),

    html.Div(id='result-content', children=[], style={
        'display': 'none',
        'marginTop': '50px',
        'color': 'white',
        'padding': '20px',
        'fontFamily': 'Segoe UI, sans-serif'
    }),
], style={
    'background': 'linear-gradient(135deg, #1f1c2c, #928dab)',
    'minHeight': '100vh',
    'padding': '40px 20px'
})


@app.callback(
    Output('sector-dropdown', 'options'),
    Output('sector-dropdown', 'value'),
    Input('country-dropdown', 'value')
)
def update_sector_dropdown(selected_country):
    filtered_df = df[df['Country'] == selected_country]
    sectors = [{'label': s, 'value': s} for s in filtered_df['Sector'].unique()]
    return sectors, sectors[0]['value'] if sectors else None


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
        home_style = {'display': 'none'}
        result_style = {'display': 'block'}

        filtered_df = df[(df['Country'] == selected_country) & (df['Sector'] == selected_sector)]

        X = np.array(available_years, dtype=int).reshape(-1, 1)
        y = filtered_df.iloc[0, 2:].values.astype(float) / 1000  # Gg to Mt

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        scaler_X = MinMaxScaler()
        scaler_y = MinMaxScaler()

        X_train_scaled = scaler_X.fit_transform(X_train)
        X_test_scaled = scaler_X.transform(X_test)
        y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1))

        model = MLPRegressor(hidden_layer_sizes=(256, 128, 64), activation='relu', solver='adam',
                             learning_rate_init=0.010, max_iter=5000, random_state=42)
        model.fit(X_train_scaled, y_train_scaled.ravel())

        selected_year_scaled = scaler_X.transform(np.array([[int(selected_year)]]))
        predicted_emission_scaled = model.predict(selected_year_scaled)
        predicted_emission = scaler_y.inverse_transform(predicted_emission_scaled.reshape(-1, 1))[0][0]

        y_pred_scaled = model.predict(X_test_scaled)
        y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()

        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        rrmse = rmse / np.mean(y_test)

        trace1 = go.Scatter(
            x=available_years, y=y,
            mode='lines+markers',
            name='Historical Emission',
            line=dict(color='blue')
        )

        trace2 = go.Scatter(
            x=[selected_year], y=[predicted_emission],
            mode='markers+text',
            name='Predicted Emission',
            text=[f'Predicted: {predicted_emission:.5f} Mt'],
            textposition='top center',
            marker=dict(color='red', size=12)
        )

        layout = go.Layout(
            title=f"CO₂ Emission Trend for {selected_country} - {selected_sector}",
            xaxis=dict(title="Year", color='white'),
            yaxis=dict(title="CO₂ Emissions (Mt)", color='white'),
            showlegend=True,
            plot_bgcolor="#1e1e1e",
            paper_bgcolor="#1e1e1e",
            font=dict(color='white', size=14),
            hovermode='closest'
        )

        graph = dcc.Graph(
            id='emission-trend',
            figure={'data': [trace1, trace2], 'layout': layout}
        )

        if predicted_emission < 1:
            tips = "🌱 Your emission is relatively low. Keep it up! Consider planting more trees and using sustainable energy sources."
        elif 1 <= predicted_emission < 5:
            tips = "🌍 Your emission is moderate. Improve it by switching to electric vehicles, or using energy-efficient appliances."
        else:
            tips = "⚠️ High CO₂ emission detected! Use renewable energy, conserve electricity, and limit industrial emissions."

        prediction_output = html.Div([
            html.P(f"🌍 Country: {selected_country}"),
            html.P(f"🏭 Sector: {selected_sector}"),
            html.P(f"📅 Year: {selected_year}"),
            html.P(f"🔮 Predicted CO₂ Emission: {predicted_emission:.5f} Mt"),
            html.P(f"📉 MAE: {mae:.3f}"),
            html.P(f"📈 RMSE: {rmse:.3f}"),
            html.P(f"📊 RRMSE: {rrmse:.3f}"),
            graph,
            html.Div(tips, style={'marginTop': '20px', 'fontSize': '16px'})],style={'color': 'white'})

        return home_style, result_style, [prediction_output]

    return {'display': 'block'}, {'display': 'none'}, []

# Run server
if __name__ == '__main__':
   app.run(debug=True)
