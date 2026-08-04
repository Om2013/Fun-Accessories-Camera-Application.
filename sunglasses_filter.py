import cv2
face_detected=True 
cap=cv2.VideoCapture(0)
face_cascade=cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Images ----------------------
filter_path="sunglasses.png"
filter_image=cv2.imread(filter_path,cv2.IMREAD_UNCHANGED)
filter_name="Sunglasses"

if filter_image is None:
    print("Filter Image not Found.")
    exit()
#-------------------------------

ret,frame=cap.read()

def add_filter(frame,filter_image,x,y,w,h):

    # Resize the image corrosponding to the detected face.
    filter_image=cv2.resize(filter_image,(w,h))

    # Split BGRA of the filter image.
    (b,g,r,a) = cv2.split(filter_image)

    # Create a transperancy mask with a 0-1 range.
    mask=a/255.0

    # Blend each filter with the frame
    for color_channels in range(3):
        frame[y:y+h,x:x+w,color_channels]= (1-mask) *frame[y:y+h,x:x+w,color_channels] +mask * filter_image[:,:,color_channels]
       
    # Return the frame
    return frame   

while True:
    ret,frame=cap.read()
    if not ret:
        break 

    frame=cv2.flip(frame,1) # Flips 180 degrees. 
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY) # Convert to gray
    faces=face_cascade.detectMultiScale(gray,scaleFactor=1.5,minNeighbors=5)

    for (x,y,w,h) in faces:
        if filter_name=="Sunglasses":
            fw,fh=w,int(h*0.3) # 1/3 of the faces height
            fx,fy=x,y+int(h*0.3) 
            break 

        frame=add_filter(frame,filter_image,fx,fy,fw,fh)
        cv2.putText(frame,"Sunglasses",(20,40),3,cv2.FONT_HERSHEY_COMPLEX,(255,0,0),3)
 
    cv2.imshow("Fun Accessories Camera App",frame)

    key=cv2.waitKey(1) & 0xff
    if key == 27:
        exit()

cap.release()
cv2.destroyAllWindows()
     

