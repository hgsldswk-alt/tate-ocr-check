import Foundation
import PDFKit
import Vision
import CoreImage
import CoreImage.CIFilterBuiltins

struct Obs: Codable { let t: String; let c: Float; let q: [Double] }
struct Cell: Codable { let r: Int; let rs: Int; let c: Int; let cs: Int; let t: String }
struct Page: Codable { let name: String; let variant: String; let w: Int; let h: Int; let obs: [Obs]; let col: [Obs]; var tables: [[Cell]] = [] }

let ci = CIContext()

func fetch(_ url: URL) -> Data? {
    for i in 0..<4 {
        let sem = DispatchSemaphore(value: 0)
        var out: Data?
        var req = URLRequest(url: url, timeoutInterval: 60)
        req.setValue("Mozilla/5.0", forHTTPHeaderField: "User-Agent")
        URLSession.shared.dataTask(with: req) { d, _, _ in out = d; sem.signal() }.resume()
        sem.wait()
        if let d = out, d.starts(with: Data("%PDF".utf8)) { return d }
        print("retry", i, url.absoluteString)
        Thread.sleep(forTimeInterval: 5)
    }
    return nil
}

func render(_ page: PDFPage, dpi: CGFloat) -> CGImage {
    let box = page.bounds(for: .mediaBox)
    let s = dpi / 72
    let turned = page.rotation % 180 != 0
    let w = Int((turned ? box.height : box.width) * s), h = Int((turned ? box.width : box.height) * s)
    let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0,
                        space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    ctx.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
    ctx.fill(CGRect(x: 0, y: 0, width: w, height: h))
    ctx.scaleBy(x: s, y: s)
    page.draw(with: .mediaBox, to: ctx)
    return ctx.makeImage()!
}

func photo(_ img: CGImage) -> CGImage {
    let src = CIImage(cgImage: img)
    let w = src.extent.width, h = src.extent.height
    let p = CIFilter.perspectiveTransform()
    p.inputImage = src
    p.topLeft = CGPoint(x: w * 0.085, y: h * 0.975)
    p.topRight = CGPoint(x: w * 0.93, y: h * 0.945)
    p.bottomLeft = CGPoint(x: w * 0.035, y: h * 0.03)
    p.bottomRight = CGPoint(x: w * 0.985, y: h * 0.055)
    let desk = CIImage(color: CIColor(red: 0.45, green: 0.36, blue: 0.28)).cropped(to: src.extent)
    var out = p.outputImage!.composited(over: desk)
    let g = CIFilter.linearGradient()
    g.point0 = CGPoint(x: 0, y: h * 0.75)
    g.point1 = CGPoint(x: w, y: h * 0.25)
    g.color0 = CIColor(red: 1, green: 1, blue: 1)
    g.color1 = CIColor(red: 0.55, green: 0.55, blue: 0.58)
    let shade = CIFilter.multiplyCompositing()
    shade.inputImage = g.outputImage!.cropped(to: src.extent)
    shade.backgroundImage = out
    out = shade.outputImage!
    let blur = CIFilter.gaussianBlur()
    blur.inputImage = out.clampedToExtent()
    blur.radius = 0.7
    out = blur.outputImage!.cropped(to: src.extent)
    return ci.createCGImage(out, from: src.extent)!
}

func ocr(_ img: CGImage, correct: Bool) -> [Obs] {
    let r = VNRecognizeTextRequest()
    r.recognitionLevel = .accurate
    r.recognitionLanguages = ["ja-JP", "en-US"]
    r.usesLanguageCorrection = correct
    try! VNImageRequestHandler(cgImage: img, options: [:]).perform([r])
    return (r.results ?? []).compactMap { o in
        guard let top = o.topCandidates(1).first else { return nil }
        let q = [o.topLeft, o.topRight, o.bottomRight, o.bottomLeft].flatMap { [Double($0.x), 1 - Double($0.y)] }
        return Obs(t: top.string, c: top.confidence, q: q)
    }
}

func flatten(_ img: CGImage) -> CGImage {
    let r = VNDetectDocumentSegmentationRequest()
    try? VNImageRequestHandler(cgImage: img, options: [:]).perform([r])
    guard let d = r.results?.first else { print("no document found"); return img }
    let src = CIImage(cgImage: img)
    let w = src.extent.width, h = src.extent.height
    let p = CIFilter.perspectiveCorrection()
    p.inputImage = src
    p.topLeft = CGPoint(x: d.topLeft.x * w, y: d.topLeft.y * h)
    p.topRight = CGPoint(x: d.topRight.x * w, y: d.topRight.y * h)
    p.bottomLeft = CGPoint(x: d.bottomLeft.x * w, y: d.bottomLeft.y * h)
    p.bottomRight = CGPoint(x: d.bottomRight.x * w, y: d.bottomRight.y * h)
    let out = p.outputImage!
    return ci.createCGImage(out, from: out.extent)!
}

func columnOCR(_ img: CGImage, part: CGFloat = 0.24, zoom: CGFloat = 3) -> [Obs] {
    let cw = Int(CGFloat(img.width) * part)
    let strip = img.cropping(to: CGRect(x: 0, y: 0, width: cw, height: img.height))!
    let big = CIImage(cgImage: strip).transformed(by: CGAffineTransform(scaleX: zoom, y: zoom))
    let large = ci.createCGImage(big, from: big.extent)!
    return ocr(large, correct: false).map { o in
        var q = o.q
        for i in stride(from: 0, to: 8, by: 2) { q[i] = q[i] * Double(cw) / Double(img.width) }
        return Obs(t: o.t, c: o.c, q: q)
    }
}

func tables(_ img: CGImage) async -> [[Cell]] {
    guard #available(macOS 26.0, *) else { return [] }
    var req = RecognizeDocumentsRequest()
    req.textRecognitionOptions.recognitionLanguages = [Locale.Language(identifier: "ja-JP"), Locale.Language(identifier: "en-US")]
    do {
        guard let doc = try await req.perform(on: img).first?.document else { return [] }
        return doc.tables.map { table in
            var cells: [Cell] = []
            var seen = Set<String>()
            for row in table.rows {
                for cell in row where seen.insert("\(cell.rowRange.lowerBound),\(cell.columnRange.lowerBound)").inserted {
                    cells.append(Cell(r: cell.rowRange.lowerBound, rs: cell.rowRange.count, c: cell.columnRange.lowerBound,
                                      cs: cell.columnRange.count, t: cell.content.text.transcript))
                }
            }
            return cells
        }
    } catch {
        print("documents error", error)
        return []
    }
}

var pages: [Page] = []
for line in try! String(contentsOfFile: "urls.txt", encoding: .utf8).split(separator: "\n") {
    let part = line.split(separator: " ").map(String.init)
    guard part.count >= 2, let data = fetch(URL(string: part[1])!), let doc = PDFDocument(data: data) else {
        print("FAILED", line); continue
    }
    var clean = render(doc.page(at: 0)!, dpi: 200)
    if part.count == 6 {
        let c = part[2...5].map { CGFloat(Double($0)!) }
        let w = CGFloat(clean.width), h = CGFloat(clean.height)
        clean = clean.cropping(to: CGRect(x: c[0] * w, y: c[1] * h, width: (c[2] - c[0]) * w, height: (c[3] - c[1]) * h))!
    }
    let shot = photo(clean)
    for (variant, img) in [("clean", clean), ("doc", flatten(shot))] {
        let t = Date()
        let col = columnOCR(img)
        let found = await tables(img)
        print(part[0], variant, "tables", found.map { $0.count })
        for correct in [false, true] {
            let obs = ocr(img, correct: correct)
            pages.append(Page(name: part[0], variant: variant + (correct ? "_lc" : ""), w: img.width, h: img.height, obs: obs, col: col, tables: correct ? [] : found))
        }
        print(part[0], variant, img.width, img.height, col.count, String(format: "%.1fs", -t.timeIntervalSinceNow))
    }
}
try! JSONEncoder().encode(pages).write(to: URL(fileURLWithPath: "ocr.json"))
print("pages", pages.count)
