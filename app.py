import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam

# Set the page configuration
st.set_page_config(page_title="Chiller Autoencoder Anomaly Detection", layout="wide")

st.title("Chiller Anomaly Detection using Autoencoders")

st.sidebar.header("Upload your CSV file")
uploaded_file = st.sidebar.file_uploader("Choose a CSV file", type="csv")

if uploaded_file is not None:
    # Load the data
    df = pd.read_csv(uploaded_file)
    
    # Convert the Date column to datetime (if available) and sort
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values("Date")
        df.set_index("Date", inplace=True)
    
    # List of variables (all columns) 
    variables = df.columns.tolist()
    
    # Let the user select one variable to inspect its reconstruction and anomalies
    selected_variable = st.sidebar.selectbox("Select variable to visualize", variables)
    
    # Split data based on time order: 75% for training, 25% for testing
    split_idx = int(0.75 * len(df))
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]
    
    # Scale the data (fitting on training data only)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df)
    X_test = scaler.transform(test_df)
    
    # Build a simple autoencoder model
    input_dim = X_train.shape[1]
    encoding_dim = int(input_dim / 2)  # you can change the encoding dimension as needed
    
    model = Sequential([
        Dense(encoding_dim, activation='relu', input_shape=(input_dim,)),
        Dense(input_dim, activation='linear')
    ])
    model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
    
    st.markdown("### Training Autoencoder...")
    # Train the autoencoder on training data
    history = model.fit(X_train, X_train, 
                        epochs=50, 
                        batch_size=32, 
                        shuffle=True, 
                        validation_split=0.1, 
                        verbose=0)
    st.success("Autoencoder training complete!")
    
    # Reconstruct data using the autoencoder
    train_pred_scaled = model.predict(X_train)
    test_pred_scaled = model.predict(X_test)
    
    # Inverse transform the scaled predictions back to original scale
    train_pred = scaler.inverse_transform(train_pred_scaled)
    test_pred = scaler.inverse_transform(test_pred_scaled)
    
    # Get the original training and test data in original scale
    train_orig = train_df.values
    test_orig = test_df.values
    
    # Create DataFrames for easier manipulation
    train_orig_df = pd.DataFrame(train_orig, index=train_df.index, columns=train_df.columns)
    test_orig_df = pd.DataFrame(test_orig, index=test_df.index, columns=test_df.columns)
    test_pred_df = pd.DataFrame(test_pred, index=test_df.index, columns=test_df.columns)
    
    # For each variable, compute the absolute reconstruction error on training data
    train_error = np.abs(train_orig_df - pd.DataFrame(scaler.inverse_transform(model.predict(X_train)), 
                                                        index=train_df.index, columns=train_df.columns))
    
    # Set threshold for each variable as: mean error + (factor * std error)
    threshold_factor = st.sidebar.number_input("Threshold factor", value=3.0)
    thresholds = {}
    for col in train_orig_df.columns:
        mean_err = train_error[col].mean()
        std_err = train_error[col].std()
        thresholds[col] = mean_err + threshold_factor * std_err
    
    # Now compute reconstruction errors on the test set for the selected variable
    test_error = np.abs(test_orig_df[selected_variable] - test_pred_df[selected_variable])
    anomaly_mask = test_error > thresholds[selected_variable]
    anomalies = test_orig_df[selected_variable][anomaly_mask]
    
    # Calculate upper and lower bands for the selected variable (test set)
    upper_band = test_pred_df[selected_variable] + thresholds[selected_variable]
    lower_band = test_pred_df[selected_variable] - thresholds[selected_variable]
    
    # -----------------------------
    # First Graph: Full Training and Testing Data
    # -----------------------------
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Plot training data
    ax.plot(train_orig_df.index, train_orig_df[selected_variable], label="Training Data", color="blue")
    # Plot testing data (original)
    ax.plot(test_orig_df.index, test_orig_df[selected_variable], label="Test Data", color="green")
    # Plot autoencoder reconstruction for test data
    ax.plot(test_pred_df.index, test_pred_df[selected_variable], label="Reconstructed", color="orange", linestyle="--")
    
    # Plot error bands for test data
    ax.plot(test_pred_df.index, upper_band, color="red", linestyle="--", label="Upper Error Band")
    ax.plot(test_pred_df.index, lower_band, color="red", linestyle="--", label="Lower Error Band")
    
    # Highlight anomalies in the test data
    ax.scatter(anomalies.index, anomalies.values, color="magenta", s=100, label="Anomaly", zorder=5)
    
    ax.set_title(f"Autoencoder Reconstruction & Anomalies for {selected_variable}")
    ax.set_xlabel("Date")
    ax.set_ylabel(selected_variable)
    ax.legend()
    ax.grid(True)
    
    st.pyplot(fig)
    
    # -----------------------------
    # Second Graph: Test Data Only with Error Bands and Anomalies
    # -----------------------------
    fig2, ax2 = plt.subplots(figsize=(12, 6))
    
    # Plot only test data (original)
    ax2.plot(test_orig_df.index, test_orig_df[selected_variable], label="Test Data", color="green")
    # Plot autoencoder reconstruction for test data
    ax2.plot(test_pred_df.index, test_pred_df[selected_variable], label="Reconstructed", color="orange", linestyle="--")
    
    # Plot upper and lower error bands for the test data
    ax2.plot(test_pred_df.index, upper_band, color="red", linestyle="--", label="Upper Error Band")
    ax2.plot(test_pred_df.index, lower_band, color="red", linestyle="--", label="Lower Error Band")
    
    # Mark anomalies on the test data
    ax2.scatter(anomalies.index, anomalies.values, color="magenta", s=100, label="Anomaly", zorder=5)
    
    ax2.set_title(f"Test Data with Reconstruction Error Bands & Anomalies for {selected_variable}")
    ax2.set_xlabel("Date")
    ax2.set_ylabel(selected_variable)
    ax2.legend()
    ax2.grid(True)
    
    st.pyplot(fig2)
    
    # Display threshold details and anomaly metrics
    st.subheader("Threshold Details for Selected Variable")
    st.markdown(f"**Threshold (Reconstruction Error):** {thresholds[selected_variable]:.4f}")
    
    st.subheader("Detected Anomalies in Test Data")
    if anomalies.empty:
        st.write("No anomalies detected for the selected variable in the test data.")
    else:
        st.write(anomalies.reset_index().rename(columns={selected_variable: "Value"}))
    
    st.markdown("---")
    st.write("Use the sidebar to select a different variable or change the threshold factor as needed.")

else:
    st.info("Please upload a CSV file to begin.")





# import streamlit as st
# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# from datetime import datetime
# from sklearn.preprocessing import StandardScaler
# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import Dense
# from tensorflow.keras.optimizers import Adam

# # Set the page configuration
# st.set_page_config(page_title="Chiller Autoencoder Anomaly Detection", layout="wide")

# st.title("Chiller Anomaly Detection using Autoencoders")

# st.sidebar.header("Upload your CSV file")
# uploaded_file = st.sidebar.file_uploader("Choose a CSV file", type="csv")

# if uploaded_file is not None:
#     # Load the data
#     df = pd.read_csv(uploaded_file)
    
#     # Convert the Date column to datetime (if available) and sort
#     if "Date" in df.columns:
#         df["Date"] = pd.to_datetime(df["Date"])
#         df = df.sort_values("Date")
#         df.set_index("Date", inplace=True)
    
#     # List of variables (all columns) 
#     variables = df.columns.tolist()
    
#     # Let the user select one variable to inspect its reconstruction and anomalies
#     selected_variable = st.sidebar.selectbox("Select variable to visualize", variables)
    
#     # Split data based on time order: 75% for training, 25% for testing
#     split_idx = int(0.75 * len(df))
#     train_df = df.iloc[:split_idx]
#     test_df = df.iloc[split_idx:]
    
#     # Scale the data (fitting on training data only)
#     scaler = StandardScaler()
#     X_train = scaler.fit_transform(train_df)
#     X_test = scaler.transform(test_df)
    
#     # Build a simple autoencoder model
#     input_dim = X_train.shape[1]
#     encoding_dim = int(input_dim / 2)  # you can change the encoding dimension as needed
    
#     model = Sequential([
#         Dense(encoding_dim, activation='relu', input_shape=(input_dim,)),
#         Dense(input_dim, activation='linear')
#     ])
#     model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
    
#     st.markdown("### Training Autoencoder...")
#     # Train the autoencoder on training data
#     history = model.fit(X_train, X_train, 
#                         epochs=50, 
#                         batch_size=32, 
#                         shuffle=True, 
#                         validation_split=0.1, 
#                         verbose=0)
#     st.success("Autoencoder training complete!")
    
#     # Reconstruct data using the autoencoder
#     train_pred_scaled = model.predict(X_train)
#     test_pred_scaled = model.predict(X_test)
    
#     # Inverse transform the scaled predictions back to original scale
#     train_pred = scaler.inverse_transform(train_pred_scaled)
#     test_pred = scaler.inverse_transform(test_pred_scaled)
    
#     # Get the original training and test data in original scale
#     train_orig = train_df.values
#     test_orig = test_df.values
    
#     # Create DataFrames for easier manipulation
#     train_orig_df = pd.DataFrame(train_orig, index=train_df.index, columns=train_df.columns)
#     test_orig_df = pd.DataFrame(test_orig, index=test_df.index, columns=test_df.columns)
#     test_pred_df = pd.DataFrame(test_pred, index=test_df.index, columns=test_df.columns)
    
#     # For each variable, compute the absolute reconstruction error
#     # We compute the error on the training set to set thresholds for each feature
#     train_error = np.abs(train_orig_df - pd.DataFrame(scaler.inverse_transform(model.predict(X_train)), 
#                                                         index=train_df.index, columns=train_df.columns))
    
#     # Set threshold for each variable as: mean error + (factor * std error)
#     threshold_factor = st.sidebar.number_input("Threshold factor", value=3.0)
#     thresholds = {}
#     for col in train_orig_df.columns:
#         mean_err = train_error[col].mean()
#         std_err = train_error[col].std()
#         thresholds[col] = mean_err + threshold_factor * std_err
    
#     # Now compute reconstruction errors on the test set for the selected variable
#     test_error = np.abs(test_orig_df[selected_variable] - test_pred_df[selected_variable])
#     anomaly_mask = test_error > thresholds[selected_variable]
#     anomalies = test_orig_df[selected_variable][anomaly_mask]
    
#     # Plotting the results for the selected variable
#     fig, ax = plt.subplots(figsize=(12, 6))
    
#     # Plot training data
#     ax.plot(train_orig_df.index, train_orig_df[selected_variable], label="Training Data", color="blue")
#     # Plot testing data (original)
#     ax.plot(test_orig_df.index, test_orig_df[selected_variable], label="Test Data", color="green")
#     # Plot autoencoder reconstruction for test data
#     ax.plot(test_pred_df.index, test_pred_df[selected_variable], label="Reconstructed", color="orange", linestyle="--")
    
#     # Create upper and lower error bands based on the reconstruction and threshold
#     upper_band = test_pred_df[selected_variable] + thresholds[selected_variable]
#     lower_band = test_pred_df[selected_variable] - thresholds[selected_variable]
#     ax.plot(test_pred_df.index, upper_band, color="red", linestyle="--", label="Upper Error Band")
#     ax.plot(test_pred_df.index, lower_band, color="red", linestyle="--", label="Lower Error Band")
    
#     # Highlight anomalies in the test data
#     ax.scatter(anomalies.index, anomalies.values, color="magenta", s=100, label="Anomaly", zorder=5)
    
#     ax.set_title(f"Autoencoder Reconstruction & Anomalies for {selected_variable}")
#     ax.set_xlabel("Date")
#     ax.set_ylabel(selected_variable)
#     ax.legend()
#     ax.grid(True)
    
#     st.pyplot(fig)
    
#     # Display threshold details and anomaly metrics
#     st.subheader("Threshold Details for Selected Variable")
#     st.markdown(f"**Threshold (Reconstruction Error):** {thresholds[selected_variable]:.4f}")
    
#     st.subheader("Detected Anomalies in Test Data")
#     if anomalies.empty:
#         st.write("No anomalies detected for the selected variable in the test data.")
#     else:
#         st.write(anomalies.reset_index().rename(columns={selected_variable: "Value"}))
    
#     st.markdown("---")
#     st.write("Use the sidebar to select a different variable or change the threshold factor as needed.")

# else:
#     st.info("Please upload a CSV file to begin.")
