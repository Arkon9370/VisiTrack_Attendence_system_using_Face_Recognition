VisiTrack: Attendance System using Face Recognition
===================================================

VisiTrack is a real-time attendance system that leverages facial recognition technology. This project is designed to automate the process of marking attendance by identifying individuals from a live video stream and recording their entry and exit times. The system is built using Python and utilizes popular libraries such as OpenCV, dlib, and face\_recognition.

How it Works
------------

The VisiTrack system operates in the following steps:

1.  **Image Loading and Encoding**: The system first loads images of authorized individuals from a specified directory. For each image, it generates a facial encoding—a unique numerical representation of the person's face.
    
2.  **Real-time Face Recognition**: VisiTrack captures video from a webcam. In each frame, it detects all visible faces and computes their facial encodings.
    
3.  **Matching and Identification**: The encodings from the video stream are compared against the pre-computed encodings of the authorized individuals. A match is confirmed if the distance between the encodings is below a certain tolerance.
    
4.  **Attendance Marking**: When a known individual is identified, their name is displayed on the video feed. The system then records their name and the current timestamp in a CSV file, marking their attendance. The system is designed to mark attendance only once per day for each person to avoid duplicate entries.
    

Features
--------

*   **Real-time Face Detection and Recognition**: Identifies multiple faces in a live video stream.
    
*   **Automated Attendance Logging**: Automatically records attendance with timestamps in a CSV file.
    
*   **Dynamic and Scalable**: New individuals can be easily added to the system by simply placing their images in the designated folder.
    

Files in this Project
---------------------

*   visi\_track\_for\_colab\_final.ipynb: A Jupyter Notebook containing the complete Python code for the VisiTrack attendance system, adapted to run in a Google Colab environment.
    

Dependencies
------------

The VisiTrack system relies on the following Python libraries:

*   **OpenCV (cv2)**: For capturing and processing video streams.
    
*   **dlib**: A C++ toolkit containing machine learning algorithms and tools for creating complex software in C++. It's a prerequisite for the face\_recognition library.
    
*   **face\_recognition**: A powerful and easy-to-use library for recognizing and manipulating faces from Python or the command line.
    
*   **NumPy**: For numerical operations, especially for handling image arrays.
    
*   **Pillow (PIL)**: A friendly fork of the Python Imaging Library (PIL) for opening, manipulating, and saving many different image file formats.
    

These dependencies can be installed using pip:

Bash

Plain textANTLR4BashCC#CSSCoffeeScriptCMakeDartDjangoDockerEJSErlangGitGoGraphQLGroovyHTMLJavaJavaScriptJSONJSXKotlinLaTeXLessLuaMakefileMarkdownMATLABMarkupObjective-CPerlPHPPowerShell.propertiesProtocol BuffersPythonRRubySass (Sass)Sass (Scss)SchemeSQLShellSwiftSVGTSXTypeScriptWebAssemblyYAMLXML`   pip install opencv-python dlib face-recognition numpy pillow   `

How to Run
----------

1.  **Set up the Environment**: Ensure you have a working webcam and have installed all the necessary dependencies.
    
2.  **Organize Images**: Create a folder and place images of the individuals you want to be recognized. Each image file should be named after the person (e.g., JohnDoe.jpg).
    
3.  **Run the Notebook**: Open the visi\_track\_for\_colab\_final.ipynb notebook in a Jupyter environment like Google Colab.
    
4.  **Update Image Path**: In the notebook, update the path to the folder containing the images of the individuals.
    
5.  **Execute the Code**: Run the cells in the notebook. This will start the webcam feed, and the system will begin detecting and recognizing faces, marking attendance in a CSV file named with the current date (e.g., 2023-10-27.csv).