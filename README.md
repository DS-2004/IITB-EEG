# Flask + React Project

## 📌 Overview

This project uses **Flask** as the backend (API) and **React** as the frontend (UI).
The backend handles data processing and API routes, while the frontend provides a responsive user interface.

---

## ⚙️ Prerequisites

Make sure you have the following installed:

* **Python** (≥ 3.8)
* **Node.js** (≥ 16.x) & **npm** or **yarn**
* **Git**
* **pip** (Python package manager)

---

## 🔧 Backend Setup (Flask)

1. **Clone the repository**

   ```bash
   git clone https://github.com/your-username/your-repo.git
   cd your-repo/backend
   ```

2. **Create a virtual environment**

   ```bash
   python -m venv venv
   ```

3. **Activate the environment**

   * On Windows:

     ```bash
     venv\Scripts\activate
     ```
   * On Mac/Linux:

     ```bash
     source venv/bin/activate
     ```

4. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

5. **Run the Flask server**

   ```bash
   flask run
   ```

   By default, the backend will run at **[http://127.0.0.1:5000](http://127.0.0.1:5000)**

---

## 🎨 Frontend Setup (React)

1. Go to the frontend folder

   ```bash
   cd ../frontend
   ```

2. Install dependencies

   ```bash
   npm install
   # or
   yarn install
   ```

3. Start the React development server

   ```bash
   npm start
   # or
   yarn start
   ```

   By default, the frontend will run at **[http://localhost:3000](http://localhost:3000)**

---

## 🚀 Running the Full Project

* **Step 1:** Start the Flask backend
* **Step 2:** Start the React frontend
* The React app will call the Flask API at **[http://127.0.0.1:5000](http://127.0.0.1:5000)**

---

## 🛠️ Environment Variables

Create a `.env` file in the **backend** and **frontend** folders if needed:

* **Backend (.env)**

  ```
  FLASK_ENV=development
  SECRET_KEY=your_secret_key
  ```

* **Frontend (.env)**

  ```
  REACT_APP_API_URL=http://127.0.0.1:5000
  ```

-

## ✅ Notes

* Always activate the **virtual environment** before running Flask.
* Ensure backend is running before accessing APIs from React.
* Use `npm run build` to build the frontend for production and serve it via Flask if needed.


