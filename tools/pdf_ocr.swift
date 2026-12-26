import Foundation
import PDFKit
import Vision
import CoreGraphics

struct Observation: Codable {
    let text: String
    let confidence: Float
    let x: Double
    let y: Double
    let width: Double
    let height: Double
}

struct PageResult: Codable {
    let page: Int
    let width: Int
    let height: Int
    let observations: [Observation]
}

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(2)
}

if CommandLine.arguments.count < 3 {
    fail("Usage: pdf_ocr <input.pdf> <output.jsonl> [--start-page N] [--end-page N] [--dpi N] [--lang code]")
}

let inputURL = URL(fileURLWithPath: CommandLine.arguments[1])
let outputURL = URL(fileURLWithPath: CommandLine.arguments[2])
var startPage = 1
var endPage: Int? = nil
var dpi = 220
var languages = ["zh-Hans", "en-US"]
var index = 3
while index < CommandLine.arguments.count {
    let flag = CommandLine.arguments[index]
    guard index + 1 < CommandLine.arguments.count else { fail("Missing value for \(flag)") }
    let value = CommandLine.arguments[index + 1]
    switch flag {
    case "--start-page": startPage = Int(value) ?? startPage
    case "--end-page": endPage = Int(value) ?? endPage
    case "--dpi": dpi = Int(value) ?? dpi
    case "--lang":
        languages = value.split(separator: ",").map(String.init)
    default: fail("Unknown option \(flag)")
    }
    index += 2
}

guard let document = PDFDocument(url: inputURL) else { fail("Cannot open PDF \(inputURL.path)") }
let lastPage = endPage ?? document.pageCount
guard startPage >= 1, lastPage >= startPage, lastPage <= document.pageCount else { fail("Invalid page range") }

try? FileManager.default.createDirectory(at: outputURL.deletingLastPathComponent(), withIntermediateDirectories: true)
FileManager.default.createFile(atPath: outputURL.path, contents: nil)
guard let output = try? FileHandle(forWritingTo: outputURL) else { fail("Cannot write output") }
defer { try? output.close() }

let scale = CGFloat(dpi) / 72.0
for pageNumber in startPage...lastPage {
    autoreleasepool {
        guard let page = document.page(at: pageNumber - 1) else { return }
        let bounds = page.bounds(for: .mediaBox)
        let width = max(1, Int(ceil(bounds.width * scale)))
        let height = max(1, Int(ceil(bounds.height * scale)))
        guard let context = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return }
        context.setFillColor(CGColor(gray: 1, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: width, height: height))
        context.scaleBy(x: scale, y: scale)
        context.translateBy(x: -bounds.minX, y: -bounds.minY)
        page.draw(with: .mediaBox, to: context)
        guard let image = context.makeImage() else { return }
        let request = VNRecognizeTextRequest()
        request.recognitionLevel = .accurate
        request.usesLanguageCorrection = false
        request.recognitionLanguages = languages
        request.minimumTextHeight = 0.008
        let handler = VNImageRequestHandler(cgImage: image, options: [:])
        do {
            try handler.perform([request])
            let observations = (request.results ?? []).compactMap { observation -> Observation? in
                guard let candidate = observation.topCandidates(1).first else { return nil }
                let box = observation.boundingBox
                return Observation(text: candidate.string, confidence: candidate.confidence,
                                   x: Double(box.minX), y: Double(1.0 - box.maxY),
                                   width: Double(box.width), height: Double(box.height))
            }
            let result = PageResult(page: pageNumber, width: width, height: height, observations: observations)
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys]
            if let data = try? encoder.encode(result) {
                output.write(data)
                output.write(Data("\n".utf8))
            }
        } catch {
            FileHandle.standardError.write(Data("OCR failed page \(pageNumber): \(error)\n".utf8))
        }
    }
}
