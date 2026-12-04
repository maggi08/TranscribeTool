// Draws a transparent 1080x1920 PNG with two caption lines on dark plates and
// prints, as JSON, where each line was put (shares of the frame, origin top-left).
// Usage: osascript -l JavaScript titled_overlay.jxa.js <out.png>
ObjC.import('AppKit');
ObjC.import('Foundation');

function run(argv) {
  var W = 1080, H = 1920;
  var rep = $.NSBitmapImageRep.alloc.initWithBitmapDataPlanesPixelsWidePixelsHighBitsPerSampleSamplesPerPixelHasAlphaIsPlanarColorSpaceNameBytesPerRowBitsPerPixel(
    $(), W, H, 8, 4, true, false, $.NSDeviceRGBColorSpace, 0, 0);
  var ctx = $.NSGraphicsContext.graphicsContextWithBitmapImageRep(rep);
  $.NSGraphicsContext.saveGraphicsState;
  $.NSGraphicsContext.setCurrentContext(ctx);

  var font = $.NSFont.boldSystemFontOfSize(84);
  var attrs = $.NSMutableDictionary.alloc.init;
  attrs.setObjectForKey(font, $.NSFontAttributeName);
  attrs.setObjectForKey($.NSColor.whiteColor, $.NSForegroundColorAttributeName);

  // top-left y of each line, in pixels from the top
  var lines = [{text: 'BIG TITLE TEXT', top: 300}, {text: 'lower caption words', top: 1500}];
  var out = [];
  lines.forEach(function (ln) {
    var str = $.NSString.stringWithString(ln.text);
    var size = str.sizeWithAttributes(attrs);
    var x = (W - size.width) / 2, h = size.height;
    var yBottomLeft = H - ln.top - h;
    $.NSColor.blackColor.setFill;
    $.NSBezierPath.fillRect($.NSMakeRect(x - 30, yBottomLeft - 20, size.width + 60, h + 40));
    str.drawAtPointWithAttributes($.NSMakePoint(x, yBottomLeft), attrs);
    out.push({text: ln.text, box: [x / W, ln.top / H, (x + size.width) / W, (ln.top + h) / H]});
  });
  $.NSGraphicsContext.restoreGraphicsState;

  var png = rep.representationUsingTypeProperties($.NSBitmapImageFileTypePNG, $());
  png.writeToFileAtomically($(argv[0]), true);
  return JSON.stringify(out);
}
