import io
import csv
import time
import numpy as np
import pandas as pd
import streamlit as st
import torch
from torch import nn, optim
from torch.utils.data import TensorDataset, DataLoader

st.markdown(
    "<h1 style = 'text-align: center;'>Classification Neural Network Simulation</h1>",
    unsafe_allow_html = True
)

file = st.file_uploader("Upload your input data with the final column being the classifications and all previous columns being features.", type = ["csv", "xls", "xlsx"])

if "data_file" not in st.session_state:
    st.session_state.data_file = file

if "test_file" not in st.session_state:
    st.session_state.test_file = None

if "neuron_counts" not in st.session_state:
    st.session_state.neuron_counts = []

if "batch_size" not in st.session_state:
    st.session_state.batch_size = 1

if "epoch_count" not in st.session_state:
    st.session_state.epoch_count = 1

if "model" not in st.session_state:
    st.session_state.model = None

if "index_to_category" not in st.session_state:
    st.session_state.index_to_category = None

if "category_to_index" not in st.session_state:
    st.session_state.category_to_index = None

if file != st.session_state.data_file:
    st.session_state.data_file = file
    st.session_state.test_file = None
    st.session_state.neuron_counts = []
    st.session_state.batch_size = 1
    st.session_state.epoch_count = 1
    st.session_state.model = None

b = st.number_input("How many training examples will be in each batch?", min_value = 1, step = 1)
if b != st.session_state.batch_size:
    st.session_state.batch_size = b

e = st.number_input("How many times will the dataset be passed through the model?", min_value = 1, step = 1)
if e != st.session_state.epoch_count:
    st.session_state.epoch_count = e

st.write("Add hidden layers:")
neuron_count = st.number_input("Neuron Count", min_value = 1, step = 1)
if st.button("Add Layer"):
    st.session_state.neuron_counts.append(neuron_count)

if st.button("Train Model"):
    training_status = st.empty()
    training_status.write("Model training...")

    if st.session_state.data_file.type == "csv":
        df = pd.read_csv(st.session_state.data_file)
    else:
        df = pd.read_excel(st.session_state.data_file)

    df.dropna(inplace = True)
    targets = df.iloc[:, -1]
    categories = sorted(set(targets))
    index_to_category = {i: category for i, category in enumerate(categories)}
    category_to_index = {category: i for i, category in index_to_category.items()}

    st.session_state.index_to_category = index_to_category
    st.session_state.category_to_index = category_to_index

    targets = targets.map(category_to_index)
    features = df.iloc[:, :-1]
    features = pd.get_dummies(features)

    X = torch.tensor(features.values, dtype = torch.float32)
    y = torch.tensor(targets.values, dtype = torch.uint64)
    dataset = TensorDataset(X, y)
    data_loader = DataLoader(dataset, batch_size = st.session_state.batch_size, shuffle = True)

    class NeuralNetwork(nn.module):
        def __init__(self):
            super().__init__()
            layers = []
            layers.append(nn.Linear(features.shape[1], st.session_state.neuron_counts[0]))
            layers.append(nn.ReLU())
            layer_count = len(st.session_state.neuron_counts)
            for i in range(layer_count - 1):
                layers.append(nn.Linear(st.session_state.neuron_counts[i], st.session_state.neuron_counts[i + 1]))
                layers.append(nn.ReLU())
            layers.append(nn.Linear(st.session_state.neuron_counts[layer_count - 1], len(categories)))
            self.network = nn.Sequential(*layers)

        def forward(self, x):
            x = self.network(x)
            return x

    model = NeuralNetwork()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr = 0.005)

    for epoch in range(st.session_state.epoch_count):
        model.train()
        total_loss = 0

        for feature_batch, target_batch in data_loader:
            feature_batch, target_batch = feature_batch.to(device), target_batch.to(device)
            optimizer.zero_grad()
            output = model(feature_batch)
            loss = criterion(output, target_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * feature_batch.size(0)
            training_status.write(f"Epoch {epoch + 1}/{st.session_state.epoch_count} - Loss: {(total_loss / len(data_loader)):.5f}")

    time.sleep(3)
    training_status.empty()
    st.session_state.model = model

if st.session_state.model is not None:
    test = st.file_uploader("Upload your testing data with the same format as the training data.", type = ["csv", "xls", "xlsx"])
    if test != st.session_state.test_file:
        st.session_state.test_file = test

    if st.button("Test Model"):
        if st.session_state.test_file.type == "csv":
            df = pd.read_csv(st.session_state.test_file)
        else:
            df = pd.read_excel(st.session_state.test_file)

        df.dropna(inplace = True)
        targets = df.iloc[:, -1]
        targets = targets.map(st.session_state.category_to_index)
        features = df.iloc[:, :-1]
        features = pd.get_dummies(features)

        X = torch.tensor(features, dtype = torch.float32)
        y = torch.tensor(targets, dtype = torch.uint64)
        test_set = TensorDataset(X, y)
        test_loader = DataLoader(test_set, batch_size = st.session_state.batch_size, shuffle = False)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        st.session_state.model.eval()
        correct_predictions = 0
        
        with torch.no_grad():
            for feature_batch, target_batch in test_loader:
                feature_batch, target_batch = feature_batch.to(device), target_batch.to(device)
                outputs = st.session_state.model(feature_batch)
                _, predicted_classes = torch.max(outputs, dim = 1)
                correct_predictions += (predicted_classes == target_batch).sum().item()

        st.write(f"The accuracy of your model is {((correct_predictions / len(test_loader.dataset)) * 100):5f}.")

        input_dim = torch.randn(1, features.shape[1])
        model_export = torch.jit.trace(st.session_state.model, input_dim)
        buffer = io.BytesIO()
        torch.jit.save(model_export, buffer)
        st.download_button("Export Model", data = buffer.getvalue(), file_name = "model.pt", mime="application/octet-stream")

        previous_input = None
        current_input = st.file_uploader("Upload data to receive a classification", type = ["csv", "xls", "xlsx"])

        if current_input != previous_input:
            previous_input = current_input
            if st.session_state.test_file.type == "csv":
                df = pd.read_csv(st.session_state.test_file)
            else:
                df = pd.read_excel(st.session_state.test_file)

            df.dropna(inplace = True)
            targets = df.iloc[:, -1]
            targets = targets.map(st.session_state.category_to_index)
            features = df.iloc[:, :-1]
            features = pd.get_dummies(features)
            X = torch.tensor(features, dtype = torch.float32)
            y = torch.tensor(targets, dtype = torch.uint64)
            test_set = TensorDataset(X, y)
            test_loader = DataLoader(test_set, batch_size = 1, shuffle = False)
            st.session_state.model.eval()

            prediction_indices = None
            with torch.no_grad():
                for feature_batch, target_batch in test_loader:
                    feature_batch, target_batch = feature_batch.to(device), target_batch.to(device)
                    outputs = st.session_state.model(feature_batch)
                    _, predicted_classes = torch.max(outputs, dim = 1)
                    prediction_indices = predicted_classes.tolist()
            
            predictions = list(map(st.session_state.index_to_category, prediction_indices))
            csv_string = None
            with io.StringIO() as csv_buffer:
                file_writer = csv.writer(csv_buffer)
                for prediction in predictions:
                    file_writer.writerow([prediction])

                csv_string = csv_buffer.getvalue()

            st.download_button("Download Predictions", data = csv_string, file_name = "predictions.csv", mime = "text/csv")