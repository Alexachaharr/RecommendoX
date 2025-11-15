ReccomendoX – Movie Recommendation System

ReccomendoX is a Flask-based movie recommendation web application that provides personalized movie suggestions using machine learning models. It includes user authentication, an SQLite database, and a clean web interface built with HTML, CSS, JavaScript, and Jinja2 templates.

Overview

ReccomendoX uses a content-based filtering approach where movie similarity is calculated using a pretrained cosine similarity matrix. Two pickle files are used: one containing movie metadata and the other containing similarity scores. The system returns the most similar movies efficiently without retraining the model.

The project includes user login, registration, movie search, and a dynamic recommendation feature.

Features

User authentication with secure password hashing.
Content-based movie recommendation using cosine similarity.
Pretrained pickle models for fast responses.
SQLite database for storing user information.
Clean, responsive Flask web interface.
Search and recommendation results displayed instantly.

Project Structure

ReccomendoX
│
├── app.py
├── models
│ ├── similarity.pkl
│ └── movies_dict.pkl
├── static
│ ├── css
│ └── js
├── templates
│ ├── index.html
│ ├── login.html
│ ├── register.html
│ └── recommend.html
├── database.sqlite3
└── README.md

Installation and Setup

Step 1: Clone the repository
git clone https://github.com/your-username/ReccomendoX.git

cd ReccomendoX

Step 2: Create a virtual environment
python -m venv venv
source venv/bin/activate (Mac/Linux)
venv\Scripts\activate (Windows)

Step 3: Install dependencies
pip install -r requirements.txt

Step 4: Run the application
python app.py

Step 5: Open the application in a browser
http://127.0.0.1:5000

How the Recommendation Engine Works

The system loads two pickle files: one containing movie metadata and one containing a cosine similarity matrix.
When a user selects a movie, the application finds its index, retrieves similarity scores for all other movies, and returns the top similar ones.
This method ensures fast recommendations because no real-time training is required.

Technologies Used

Flask for backend routing and logic
Python for the core application
Scikit-learn for generating similarity matrices
SQLite3 for local database management
HTML, CSS, JavaScript, and Jinja2 for the user interface
Werkzeug for password hashing

Future Enhancements

Integration of collaborative filtering.
User-specific profiles and personalized preferences.
Movie rating and review system.
Admin dashboard for managing movies and analytics.
Deployment on Render, Railway, AWS, or similar platforms.

Contributing

To contribute, fork the repository, make your changes, and submit a pull request. Issues can also be opened for bug reports or feature requests.
