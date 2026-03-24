import org.opencv.core.*;
import org.opencv.videoio.VideoCapture;
import org.opencv.videoio.Videoio;
import org.opencv.imgproc.Imgproc;
import org.opencv.imgproc.Moments; 
import org.opencv.highgui.HighGui;
import java.util.ArrayList;
import java.util.List;

public class Main {
    static { System.loadLibrary(Core.NATIVE_LIBRARY_NAME); }

    public static void main(String[] args) {
        VideoCapture capture = new VideoCapture(0, Videoio.CAP_DSHOW);
        Mat frame = new Mat();
        Mat canvas = null;
        Point lastPoint = null;
        Scalar drawColor = new Scalar(255, 0, 0); 

        while (capture.read(frame)) {
            Core.flip(frame, frame, 1); 
            if (canvas == null) canvas = Mat.zeros(frame.size(), frame.type());

            // 1. Professional UI
            Imgproc.rectangle(frame, new Point(0,0), new Point(100,50), new Scalar(255,0,0), -1); 
            Imgproc.rectangle(frame, new Point(110,0), new Point(210,50), new Scalar(0,255,0), -1); 
            Imgproc.rectangle(frame, new Point(220,0), new Point(320,50), new Scalar(0,0,255), -1); 
            Imgproc.putText(frame, "CLEAR", new Point(350, 35), Imgproc.FONT_HERSHEY_SIMPLEX, 0.7, new Scalar(255,255,255), 2);

            Mat hsv = new Mat();
            Imgproc.cvtColor(frame, hsv, Imgproc.COLOR_BGR2HSV);

            // Wide tracking range for Blue
            Scalar lower = new Scalar(90, 50, 50); 
            Scalar upper = new Scalar(130, 255, 255);
            Mat mask = new Mat();
            Core.inRange(hsv, lower, upper, mask);

            // 2. Advanced Noise Filtering
            Imgproc.erode(mask, mask, Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, new Size(5, 5)));
            Imgproc.dilate(mask, mask, Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, new Size(7, 7)));

            List<MatOfPoint> contours = new ArrayList<>();
            Imgproc.findContours(mask, contours, new Mat(), Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE);

            if (!contours.isEmpty()) {
                double maxArea = -1; int maxIdx = -1;
                for (int i = 0; i < contours.size(); i++) {
                    double area = Imgproc.contourArea(contours.get(i));
                    if (area > maxArea) { maxArea = area; maxIdx = i; }
                }

                if (maxArea > 500) { // Stability threshold
                    Moments m = Imgproc.moments(contours.get(maxIdx));
                    Point center = new Point(m.get_m10() / m.get_m00(), m.get_m01() / m.get_m00());

                    if (center.y < 50) {
                        if (center.x < 100) drawColor = new Scalar(255,0,0);
                        else if (center.x < 210) drawColor = new Scalar(0,255,0);
                        else if (center.x < 320) drawColor = new Scalar(0,0,255);
                        else if (center.x > 350) canvas = Mat.zeros(frame.size(), frame.type());
                    } else if (lastPoint != null) {
                        // 3. STABILIZATION FILTER: Only draw if moved more than 7 pixels
                        double dist = Math.sqrt(Math.pow(center.x - lastPoint.x, 2) + Math.pow(center.y - lastPoint.y, 2));
                        if (dist > 7) {
                            Imgproc.line(canvas, lastPoint, center, drawColor, 4); // Thinner line for writing
                        }
                    }
                    lastPoint = center;
                    Imgproc.circle(frame, center, 8, drawColor, -1);
                }
            } else { lastPoint = null; }

            Mat combined = new Mat();
            Core.addWeighted(frame, 0.8, canvas, 1, 0, combined);
            HighGui.imshow("B.Tech Final Project: Air Canvas Pro", combined);
            
            if (HighGui.waitKey(1) == 27) break; 
        }
        capture.release();
        HighGui.destroyAllWindows();
        System.exit(0);
    }
}