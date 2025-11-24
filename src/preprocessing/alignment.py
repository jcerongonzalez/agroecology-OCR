import cv2
import numpy as np

def order_points(pts):
    """
    Orders coordinates in the order: top-left, top-right, bottom-right, bottom-left.
    """
    rect = np.zeros((4, 2), dtype="float32")
    
    # the top-left point will have the smallest sum, whereas
    # the bottom-right point will have the largest sum
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    
    # now, compute the difference between the points, the
    # top-right point will have the smallest difference,
    # whereas the bottom-left will have the largest difference
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    
    return rect

def four_point_transform(image, pts):
    """
    Applies a perspective transform to obtain a top-down view of the image.
    """
    rect = order_points(pts)
    (tl, tr, br, bl) = rect
    
    # compute the width of the new image, which will be the
    # maximum distance between bottom-right and bottom-left
    # x-coord or the top-right and top-left x-coord
    widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    maxWidth = max(int(widthA), int(widthB))
    
    # compute the height of the new image, which will be the
    # maximum distance between the top-right and bottom-right
    # y-coord or the top-left and bottom-left y-coord
    heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    maxHeight = max(int(heightA), int(heightB))
    
    # now that we have the dimensions of the new image, construct
    # the set of destination points to obtain a "birds eye view",
    # (i.e. top-down view) of the image, again specifying points
    # in the top-left, top-right, bottom-right, and bottom-left
    # order
    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]], dtype="float32")
    
    # compute the perspective transform matrix and then apply it
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))
    
    return warped

def detect_document(image, debug=False):
    """
    Detects the document contour in the image.
    Returns the warped (aligned) image and the contour found.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 75, 200)
    
    cnts = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = cnts[0] if len(cnts) == 2 else cnts[1]
    
    docCnt = None
    
    if len(cnts) > 0:
        cnts = sorted(cnts, key=cv2.contourArea, reverse=True)
        
        image_area = image.shape[0] * image.shape[1]
        min_area = image_area * 0.10 # Document must be at least 10% of the image
        
        for c in cnts:
            area = cv2.contourArea(c)
            if area < min_area:
                continue
            
            peri = cv2.arcLength(c, True)
            
            # Try different epsilons to find a 4-sided polygon
            for eps_factor in [0.02, 0.03, 0.04, 0.05]:
                approx = cv2.approxPolyDP(c, eps_factor * peri, True)
                if len(approx) == 4:
                    docCnt = approx
                    break
            
            if docCnt is None:
                # Try convex hull
                hull = cv2.convexHull(c)
                peri_hull = cv2.arcLength(hull, True)
                approx_hull = cv2.approxPolyDP(hull, 0.02 * peri_hull, True)
                
                if debug:
                    print(f"Hull points: {len(hull)}, Approx hull: {len(approx_hull)}")
                
                if len(approx_hull) == 4:
                    docCnt = approx_hull
                    break
            
            if docCnt is not None:
                break
                
    if docCnt is None:
        # Fallback: if no 4-sided polygon found, try the largest contour anyway
        # or just return the original image if we can't find it.
        # For now, let's raise a more informative error
        raise ValueError("Could not find a 4-sided document contour > 10% image area.")
        
    warped = four_point_transform(image, docCnt.reshape(4, 2))
    return warped, docCnt
