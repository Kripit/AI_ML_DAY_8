import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import logging
from torch.cuda.amp import autocast, GradScaler
from torch.optim.lr_scheduler  import CosineAnnealingLR , ReduceLROnPlateau
import yfinance as yf
import pandas as pd 
import os 
import warnings
from datetime import datetime ,timedelta


from sklearn.metrics import mean_absolute_error , mean_squared_error , r2_score
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, Dataset

warnings.filterwarnings("ignore")

logging.basicConfig(level = logging.INFO , format = 
                    '%(asctime)s - %(name)s - %(levelname)s - %(message)s ',
                    handlers = [logging.StreamHandler(), logging.FileHandler("stock_predictions.log")],
)
logger = logging.getLogger(__name__)


#Configuration class 

class Config:
    
        def __init__(self):
    
    # Data parameters
            
            self.data_dir = "./stock_data"
            self.sequence_length = 60 # 60 days of historical data for predicton
            self.predict_steps = 1 # single-step prediction (easier to validate )
            
    # training parameters - desgined to prevent overfitting 
    
            self.epochs = 100
            self.batch_size = 32 # larger batch size for stable gradient
            self.patience = 15 # early stopping patience
    
    # Model architecture parameters
    
            self.hidden_state = 64 # 128 might cause overfitting so 128
            self.num_layers = 2   
            self.dropout = 0.3
            
    # Optimizations parameters
            
            self.lr = 0.001
            self.weight_decay =  1e-4
            self.clip_grad_norm = 1.0 
            
    # file paths 
            self.model_path ="best_Stock_rnn_model.pt"
            self.scaler_path = "stock_scaler.pkl"
            
            
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            
            os.makedirs(self.data_dir , exist_ok = True)
            for split in ["train" , "val" , "test"]:
                os.makedirs(os.path.join(self.data_dir, split), exist_ok = True)
            
            
#downloading the dataset , stock dataset for train test val

# Downloading the dataset , stock dataset for train test val

class StockDataDownloader:
    """
    Downloads and preprocesses stock data with proper train , test , val splits
    includes data normalization and feature engineering
    """
    
    def __init__(self, config):
        self.config = config
        self.scaler = MinMaxScaler(feature_range=(-1,1))
        
    def download_stock_data(self, symbol ="AAPL", years = 5):
        
        end_date = datetime.now()
        start_date = end_date - timedelta(days = years *365)
        
        logger.info(f"Downloading {symbol}  data from {start_date.date()} to {end_date.date()}")
        
        try : 
            stock_data = yf.download(
                symbol, 
                start = start_date.strftime("%Y-%m-%d"),
                end = end_date.strftime("%Y-%m-%d"),
                progress = False,
            )
            if stock_data.empty:
                raise ValueError(f"No data found for symbol {symbol}")
            
            stock_data.reset_index(inplace=True)  #  reset index to make date a column
            
            stock_data = self.add_technical_indicators(stock_data)
            
            raw_data_path =  os.path.join(self.config.data_dir , f"{symbol}_raw.csv")
            stock_data.to_csv(raw_data_path, index = False)
            
            
            logger.info(f"downloaded {len(stock_data)} days of data for {symbol}")
            return stock_data
        
        except Exception as e:
            
            logger.error(f"Error downloading data for {symbol}: {str(e)}")
            raise
        
    def add_technical_indicators(self, df):
        """
        Adding technical indicators to improve prediction accuracy.
        These features help the model understand market trends.
        """
        # Moving averages
        df["MA_5"] = df["Close"].rolling(window=5).mean()
        df["MA_10"] =  df["Close"].rolling(window=10).mean()
        df["MA_20"] = df["Close"].rolling(window=20).mean()
        
        
        df["Returns"] = df["Close"].pct_change()
        #.pct_change() calculates the percentage change between the current value and the previous one
        
        
        #.rolling(window=10) means we take a sliding window of 10 days. , .std() means we calculate the standard deviation of returns in that window.

        # Standard deviation in finance = measure of volatility (risk, uncertainty, how much returns fluctuate).

        # Higher volatility = more risky stock.
        df["Volatility"] = df["Returns"].rolling(window=10).std()
        
        df["Price_Range"] =  (df["Close"] - df["Low"]) / (df["High"] - df["Low"])
        
        df["Volume_MA"] =  df["Volume"].rolling(window=10).mean()
        
        df.fillna(method="bfill", inplace=True)
        df.fillna(method="ffill", inplace=True)

        return df
    
    def prepare_data_splits(self, data, symbol):
       """
        Split data into train/validation/test sets with proper temporal ordering.
        This is crucial for time series data - we can't randomly shuffle.
       """
       data = data.sort_values("Date").reset_index(drop = True)
       
       total_len = len(data)
       
       train_len =  int(total_len * 0.7)
       
       val_len =  int(total_len * 0.15)
       
       
       train_data = data[:train_len].copy()
       val_data = data[train_len : train_len + val_len].copy()
       test_data = data[train_len + val_len :].copy()
       
       feature_columns = [
           "Close",
           "Volume",
           "MA_5",
           "MA_10",
           "MA_20",
           "Volatility",
           "Price_Range",
           "Volume_MA",
       ]
       
       self.scaler.fit(train_data[feature_columns])
       
       train_data[feature_columns] = self.scaler.transform(train_data[feature_columns])
       
       val_data[feature_columns] =  self.scaler.transform(val_data[feature_columns])
       
       test_data[feature_columns] = self.scaler.transform(test_data[feature_columns])
       
       train_data.to_csv(os.path.join(self.config.data_dir , "train", f"{symbol}.csv"), index=False)
       
       val_data.to_csv(os.path.join(self.config.data_dir, "train", f"{symbol}.csv"), index=False)
       
       test_data.to_csv(os.path.join(self.config.data_dir, "test", f"{symbol}.csv"), index=False)     
       
       import joblib
       
       joblib.dump(self.scaler , self.config.scaler_path)
       
       logger.info(f"Data split completed: Train={len(train_data)}, val={len(val_data)}, Test={len(test_data)}")
       
       return train_data , val_data , test_data
    