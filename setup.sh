#!/bin/bash

echo "Starting setup for Resume Master Vault..."

# Create Python 3.11 virtual environment
echo "Creating venv..."
python3.11 -m venv venv

# Activate venv
source venv/bin/activate

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt

# Initialize Django project if it doesn't exist
if [ ! -f "manage.py" ]; then
    echo "Creating Django project config..."
    django-admin startproject config .
fi

# Run Django migrations
echo "Running migrations..."
python manage.py migrate

cat << EOF
====================================================
Setup Complete!

Next steps:
1. Set your Groq API key:
   export GROQ_API_KEY=your_groq_api_key
2. Optional: set a Groq model override:
   export GROQ_MODEL=llama-3.1-8b-instant

To start the server:
   source venv/bin/activate
   python manage.py runserver
====================================================
EOF
