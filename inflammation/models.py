"""Module containing models representing patients and their data.

The Model layer is responsible for the 'business logic' part of the software.

Patients' data is held in an inflammation table (2D array) where each row contains
inflammation data for a single patient taken over a number of days and each column
represents a single day across all patients.
"""

import os
import json
import glob
import numpy as np

class CSVDataSource:
    """
    Loads all the inflammation CSV files within a specified directory.
    """
    def __init__(self, data_dir):
        self.data_dir = data_dir

    def load_inflammation_data(self):
        data_file_paths = glob.glob(os.path.join(self.data_dir, 'inflammation*.csv'))
        if len(data_file_paths) == 0:
            raise ValueError(f"No inflammation data CSV files found in path {self.data_dir}")
        data = map(load_csv, data_file_paths)
        return list(data)

class JSONDataSource:
    """
    Loads all the inflammation JSON files within a specified directory.
    """
    def __init__(self, data_dir):
        self.data_dir = data_dir

    def load_inflammation_data(self):
        data_file_paths = glob.glob(os.path.join(self.data_dir, 'inflammation*.json'))
        if len(data_file_paths) == 0:
            raise ValueError(f"No inflammation data JSON files found in path {self.data_dir}")
        data = map(load_json, data_file_paths)
        return list(data)

def load_csv(filename: str) -> np.ndarray:
    """Load a Numpy array from csv

        Parameters
        ----------
        filename : str
            path to the csv file

        Returns
        -------
        np.ndarray
            2D array of inflammation data
    """
    return np.loadtxt(fname=filename, delimiter=',')

def load_json(filename):
    """Load a numpy array from a JSON document.
    
    Expected format:
    [
      {
        "observations": [0, 1]
      },
      {
        "observations": [0, 2]
      }    
    ]
    :param filename: Filename of JSON file to load
    """
    with open(filename, 'r', encoding='utf-8') as file:
        data_as_json = json.load(file)
        return [np.array(entry['observations']) for entry in data_as_json]


def daily_mean(data):
    """Calculate the daily mean of a 2D inflammation data array.

    :param data: 2D array with inflammation data
    :returns: Array of mean values for each day
    """
    return np.mean(data, axis=0)


def daily_max(data):
    """Calculate the daily max of a 2D inflammation data array.

    :param data: 2D array with inflammation data
    :returns: Array of maximum values for each day
    """
    return np.max(data, axis=0)


def daily_min(data):
    """Calculate the daily min of a 2D inflammation data array.

    :param data: 2D array with inflammation data
    :returns: Array of minimum values for each day
    """
    return np.min(data, axis=0)


def compute_standard_deviation(data):
    """Computes and returns standard deviation for data."""
    standard_deviation = np.std(data)
    return standard_deviation
  
def patient_normalise(data):
    """
    Normalise patient data from a 2D inflammation data array.

    NaN values are ignored, and normalised to 0.

    Negative values are rounded to 0.
    """

    if np.any(data < 0):
        raise ValueError('Inflammation values should not be negative')

    max_data = np.nanmax(data, axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        normalised = data / max_data[:, np.newaxis]
    normalised[np.isnan(normalised)] = 0
    normalised[normalised < 0] = 0
    return normalised


def compute_standard_deviation_by_day(data):
    """Calculates the standard deviation by day between datasets.
    
    Works out the mean inflammation value for each day across all datasets,
    compute the standard deviation from this."""

    means_by_day = map(daily_mean, data)
    means_by_day_matrix = np.stack(list(means_by_day))

    daily_standard_deviation = np.std(means_by_day_matrix, axis=0)

    return daily_standard_deviation


def analyse_data(data_source):
    """Read the datasets and pass it to std function

    Gets all the inflammation data from CSV files within a directory,
    give it to std function and get results from that,
    then plots the graphs of standard deviation of these means."""
    data = data_source.load_inflammation_data()

    daily_standard_deviation = compute_standard_deviation_by_day(data)

    return daily_standard_deviation
