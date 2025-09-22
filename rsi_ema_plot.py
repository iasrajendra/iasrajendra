import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt

def calculate_rsi(data, period):
    """
    Calculates the Relative Strength Index (RSI) for a given dataset and period.
    """
    # Calculate price changes
    delta = data['Close'].diff(1)

    # Separate gains and losses
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)

    # Calculate smoothed average gains and losses using Wilder's smoothing
    avg_gain = gain.ewm(alpha=1/period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, adjust=False).mean()

    # Calculate RS and RSI
    # Handle division by zero for avg_loss
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def plot_indicators(ticker='AAPL'):
    """
    Downloads stock data, calculates indicators, and generates a plot.
    """
    # 1. Download historical data
    # Using a 2-year period to get meaningful indicator values
    data = yf.download(ticker, period="2y")

    if data.empty:
        print(f"No data found for ticker {ticker}. Exiting.")
        return

    # 2. Calculate the required indicators
    # Exponential Moving Average (EMA) with a length of 28
    data['EMA_28'] = data['Close'].ewm(span=28, adjust=False).mean()

    # First RSI with a length of 21
    data['RSI_21'] = calculate_rsi(data, 21)

    # Second RSI with a length of 28
    data['RSI_28'] = calculate_rsi(data, 28)

    # 3. Create the plot with two subplots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 12), sharex=True, gridspec_kw={'height_ratios': [2, 1]})
    fig.suptitle(f'Technical Indicators for {ticker}', fontsize=16)

    # --- Subplot 1: Price and EMA ---
    ax1.plot(data.index, data['Close'], label='Close Price', color='black', alpha=0.8)
    ax1.plot(data.index, data['EMA_28'], label='28-period EMA', color='orange', linestyle='--')
    ax1.set_ylabel('Price (USD)', fontsize=12)
    ax1.set_title('Price and Exponential Moving Average', fontsize=14)
    ax1.legend()
    ax1.grid(True)

    # --- Subplot 2: RSIs and colored area ---
    ax2.plot(data.index, data['RSI_21'], label='21-period RSI', color='darkblue', linewidth=1.5)
    ax2.plot(data.index, data['RSI_28'], label='28-period RSI', color='darkred', linewidth=1.5)

    # Add overbought and oversold lines
    ax2.axhline(70, linestyle='--', color='gray', alpha=0.7)
    ax2.axhline(30, linestyle='--', color='gray', alpha=0.7)
    ax2.text(data.index[int(len(data.index)*0.9)], 72, 'Overbought', color='gray')
    ax2.text(data.index[int(len(data.index)*0.9)], 28, 'Oversold', color='gray')


    ax2.set_ylabel('RSI Value', fontsize=12)
    ax2.set_title('Relative Strength Index (RSI)', fontsize=14)
    ax2.set_ylim(0, 100)
    ax2.legend()
    ax2.grid(True)

    # 4. Color the area between the two RSI lines
    # Condition 1: RSI 21 is above RSI 28 (blue)
    ax2.fill_between(data.index, data['RSI_21'], data['RSI_28'],
                     where=data['RSI_21'] > data['RSI_28'],
                     facecolor='blue', alpha=0.3, interpolate=True)

    # Condition 2: RSI 21 is below RSI 28 (red)
    ax2.fill_between(data.index, data['RSI_21'], data['RSI_28'],
                     where=data['RSI_21'] <= data['RSI_28'],
                     facecolor='red', alpha=0.3, interpolate=True)

    # Final plot adjustments
    plt.xlabel('Date', fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.96]) # Adjust layout to make room for suptitle

    # Save the figure
    output_filename = 'rsi_ema_plot.png'
    plt.savefig(output_filename)
    print(f"Plot successfully generated and saved as '{output_filename}'")

if __name__ == '__main__':
    # You can change the ticker symbol here
    stock_ticker = 'AAPL'
    plot_indicators(stock_ticker)
